"""Hand-verified DPO objective, gradients, masks and honest KL reporting (M8·2)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from dpo_support import make_curator, make_preference_dataset, tiny_config
from pydantic import ValidationError

from pip_workbenches.session.reference_backend import ReferenceTransformer
from pip_workbenches.training import DPOReferenceContract
from pip_workbenches.training.methods.dpo import (
    DPO_BETA_IS_MEASURED_KL,
    DPO_BETA_NOTICE,
    DPO_KL_ABSENT_REASON,
    DPO_LOGPROB_AXES,
    DPO_LOGPROB_UNITS,
    DPO_LOSS_DEFINITION,
    DPO_MASK_AXES,
    DPO_OBJECTIVE_EXPRESSION,
    DPO_OBJECTIVE_NAME,
    HAND_COMPUTABLE_DPO_LOGPROBS,
    DPOKLReport,
    DPOValidationError,
    build_dpo_batch,
    build_reference_contract,
    collate_dpo_batch,
    compute_dpo_gradient,
    compute_dpo_kl_estimate,
    compute_dpo_loss_from_logprobs,
    compute_dpo_objective,
    compute_reference_logprob_cache,
    compute_token_kl_estimator,
    run_hand_computable_dpo_fixture,
)


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-value))


def test_named_axes_units_and_beta_not_measured_kl_are_explicit() -> None:
    assert DPO_LOGPROB_AXES == ("batch", "seq")
    assert DPO_MASK_AXES == ("batch", "seq")
    assert DPO_LOGPROB_UNITS == "nats"
    assert DPO_LOSS_DEFINITION == "dpo_sigmoid_pairwise_logratio"
    assert DPO_OBJECTIVE_NAME == "dpo_rafailov_2023_pairwise_sigmoid"
    assert "sigmoid" in DPO_OBJECTIVE_EXPRESSION
    assert "beta" in DPO_OBJECTIVE_EXPRESSION
    assert DPO_BETA_IS_MEASURED_KL is False
    assert "NOT a measured KL" in DPO_BETA_NOTICE
    assert run_hand_computable_dpo_fixture().beta_is_measured_kl is False


def test_hand_computable_log_ratios_margin_loss_and_gradients() -> None:
    fixture = HAND_COMPUTABLE_DPO_LOGPROBS
    beta = fixture["beta"]
    chosen_p = fixture["chosen_policy_logprob"]
    chosen_r = fixture["chosen_reference_logprob"]
    rejected_p = fixture["rejected_policy_logprob"]
    rejected_r = fixture["rejected_reference_logprob"]
    result = run_hand_computable_dpo_fixture()
    chosen_ratio = chosen_p - chosen_r
    rejected_ratio = rejected_p - rejected_r
    chosen_reward = beta * chosen_ratio
    rejected_reward = beta * rejected_ratio
    margin = chosen_reward - rejected_reward
    expected_loss = math.log1p(math.exp(-margin))
    expected_sig_neg = _sigmoid(-margin)
    assert result.chosen_log_ratios.tolist() == pytest.approx([chosen_ratio])
    assert result.rejected_log_ratios.tolist() == pytest.approx([rejected_ratio])
    assert result.chosen_implicit_rewards.tolist() == pytest.approx([chosen_reward])
    assert result.rejected_implicit_rewards.tolist() == pytest.approx([rejected_reward])
    assert result.margins.tolist() == pytest.approx([margin])
    assert result.mean_loss == pytest.approx(expected_loss, abs=1e-12)
    assert result.accuracy == 1.0
    assert result.gradient_chosen_logprob.tolist() == pytest.approx(
        [-beta * expected_sig_neg]
    )
    assert result.gradient_rejected_logprob.tolist() == pytest.approx(
        [beta * expected_sig_neg]
    )
    assert float(result.gradient_chosen_logprob[0]) < 0.0
    assert float(result.gradient_rejected_logprob[0]) > 0.0

    # Finite-difference check of the loss gradient w.r.t. the log-probs.
    eps = 1e-6
    plus = compute_dpo_loss_from_logprobs(
        [chosen_p + eps],
        [rejected_p],
        [chosen_r],
        [rejected_r],
        beta=beta,
    )
    minus = compute_dpo_loss_from_logprobs(
        [chosen_p - eps],
        [rejected_p],
        [chosen_r],
        [rejected_r],
        beta=beta,
    )
    numeric_chosen = (plus.mean_loss - minus.mean_loss) / (2.0 * eps)
    assert numeric_chosen == pytest.approx(float(result.gradient_chosen_logprob[0]), abs=1e-7)
    plus_r = compute_dpo_loss_from_logprobs(
        [chosen_p],
        [rejected_p + eps],
        [chosen_r],
        [rejected_r],
        beta=beta,
    )
    minus_r = compute_dpo_loss_from_logprobs(
        [chosen_p],
        [rejected_p - eps],
        [chosen_r],
        [rejected_r],
        beta=beta,
    )
    numeric_rejected = (plus_r.mean_loss - minus_r.mean_loss) / (2.0 * eps)
    assert numeric_rejected == pytest.approx(
        float(result.gradient_rejected_logprob[0]), abs=1e-7
    )


def test_multi_pair_loss_is_exact_batch_mean() -> None:
    result = compute_dpo_loss_from_logprobs(
        [-1.0, -2.5],
        [-3.0, -1.5],
        [-1.5, -2.0],
        [-2.0, -2.5],
        beta=0.25,
        pair_ids=("a", "b"),
    )
    margins = np.asarray(
        [
            0.25 * ((-1.0 - (-1.5)) - (-3.0 - (-2.0))),
            0.25 * ((-2.5 - (-2.0)) - (-1.5 - (-2.5))),
        ]
    )
    expected_losses = np.logaddexp(0.0, -margins)
    assert result.margins.tolist() == pytest.approx(margins.tolist())
    assert result.losses.tolist() == pytest.approx(expected_losses.tolist())
    assert result.mean_loss == pytest.approx(float(np.mean(expected_losses)))
    assert result.pair_ids == ("a", "b")
    with pytest.raises(DPOValidationError, match="beta"):
        compute_dpo_loss_from_logprobs([0.0], [0.0], [0.0], [0.0], beta=0.0)


def test_analytical_parameter_gradient_matches_finite_differences() -> None:
    config = tiny_config(max_seq_len=128)
    backend = ReferenceTransformer(config)
    dataset = make_preference_dataset(
        make_curator(),
        dataset_id="grad-ds",
        pairs=(
            ("p1", "say hi", "hi there", "bye now"),
            ("p2", "open it", "clicked open", "claimed done"),
        ),
    )
    contract = DPOReferenceContract(
        contract_id="dpo-ref-grad",
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        base_weights_sha256=backend.base_weights_sha256,
        reference_checkpoint_id=backend.identity.checkpoint_id,
        reference_checkpoint_revision=backend.identity.checkpoint_revision,
        beta=0.5,
    )
    batch = build_dpo_batch(
        dataset,
        batch_id="grad-batch",
        reference_contract=contract,
        max_seq_len=128,
    )
    collated = collate_dpo_batch(batch)
    reference_cache = compute_reference_logprob_cache(
        backend,
        collated,
        reference_contract=contract,
        dataset_sha256=dataset.dataset_sha256,
    )
    ref_map = reference_cache.logprobs_by_pair_id()
    reference_chosen = [ref_map[pair_id][0] for pair_id in collated.pair_ids]
    reference_rejected = [ref_map[pair_id][1] for pair_id in collated.pair_ids]
    objective, gradient = compute_dpo_gradient(
        backend,
        collated,
        reference_chosen,
        reference_rejected,
        beta=0.5,
    )
    assert objective.pair_ids == ("p1", "p2")
    assert objective.mean_loss > 0.0
    parameter_name = "blocks.0.attn.w_q"
    parameter = backend.parameters[parameter_name]
    analytical = np.asarray(
        gradient.parameter_gradients[parameter_name], dtype=np.float64
    )
    assert analytical.shape == parameter.shape
    epsilon = 1e-6
    for row, col in ((0, 0), (1, 2), (3, 4)):
        plus_params = {
            key: np.array(value, copy=True)
            for key, value in backend.parameters.items()
        }
        plus_params[parameter_name][row, col] += epsilon
        plus_backend = ReferenceTransformer(config)
        plus_backend.apply_weight_overrides(plus_params)
        plus_loss = compute_dpo_objective(
            plus_backend,
            collated,
            reference_chosen,
            reference_rejected,
            beta=0.5,
        ).mean_loss
        minus_params = {
            key: np.array(value, copy=True)
            for key, value in backend.parameters.items()
        }
        minus_params[parameter_name][row, col] -= epsilon
        minus_backend = ReferenceTransformer(config)
        minus_backend.apply_weight_overrides(minus_params)
        minus_loss = compute_dpo_objective(
            minus_backend,
            collated,
            reference_chosen,
            reference_rejected,
            beta=0.5,
        ).mean_loss
        numeric = (plus_loss - minus_loss) / (2.0 * epsilon)
        assert numeric == pytest.approx(
            float(analytical[row, col]), rel=1e-4, abs=1e-4
        )


def test_masked_prompt_and_padding_targets_do_not_affect_dpo_objective() -> None:
    backend = ReferenceTransformer(tiny_config(max_seq_len=128))
    dataset = make_preference_dataset(
        make_curator(),
        dataset_id="mask-ds",
        pairs=(("p1", "say hi", "hi", "no"),),
    )
    contract = build_reference_contract(
        contract_id="dpo-ref-mask",
        dataset=dataset,
        base_weights_sha256=backend.base_weights_sha256,
        reference_checkpoint_id=backend.identity.checkpoint_id,
        reference_checkpoint_revision=backend.identity.checkpoint_revision,
        beta=0.5,
    )
    batch = build_dpo_batch(
        dataset,
        batch_id="mask-batch",
        reference_contract=contract,
        max_seq_len=128,
    )
    collated = collate_dpo_batch(batch)
    reference_cache = compute_reference_logprob_cache(
        backend,
        collated,
        reference_contract=contract,
        dataset_sha256=dataset.dataset_sha256,
    )
    ref_map = reference_cache.logprobs_by_pair_id()
    reference_chosen = [ref_map["p1"][0]]
    reference_rejected = [ref_map["p1"][1]]
    baseline = compute_dpo_objective(
        backend,
        collated,
        reference_chosen,
        reference_rejected,
        beta=0.5,
    )
    # Perturb targets at masked prompt/padding positions only.
    perturbed_chosen_targets = collated.chosen_target_ids.copy()
    perturbed_chosen_targets[~collated.chosen_loss_mask] = 7
    perturbed_rejected_targets = collated.rejected_target_ids.copy()
    perturbed_rejected_targets[~collated.rejected_loss_mask] = 9
    from dataclasses import replace

    perturbed = replace(
        collated,
        chosen_target_ids=perturbed_chosen_targets,
        rejected_target_ids=perturbed_rejected_targets,
    )
    after = compute_dpo_objective(
        backend,
        perturbed,
        reference_chosen,
        reference_rejected,
        beta=0.5,
    )
    assert after.mean_loss == pytest.approx(baseline.mean_loss, abs=1e-14)
    assert after.margins.tolist() == pytest.approx(baseline.margins.tolist(), abs=1e-14)


def test_kl_is_absent_by_default_and_measured_only_when_explicitly_requested() -> None:
    report = DPOKLReport.absent()
    assert report.measured is False
    assert report.estimator is None
    assert report.units is None
    assert report.value_nats is None
    assert report.absent_reason == DPO_KL_ABSENT_REASON
    with pytest.raises(ValidationError):
        DPOKLReport(measured=False)  # missing explicit absent_reason
    with pytest.raises(ValidationError):
        DPOKLReport(measured=True, estimator="schulman_k3_nats")  # missing units
    measured = DPOKLReport.measured_value(
        estimator="schulman_k3_nats", value_nats=0.25, units="nats"
    )
    assert measured.measured is True
    assert measured.estimator == "schulman_k3_nats"
    assert measured.units == "nats"
    assert measured.value_nats == pytest.approx(0.25)
    assert measured.absent_reason is None

    delta = np.asarray([0.5, -0.5], dtype=np.float64)
    k1 = compute_token_kl_estimator(delta, estimator="schulman_k1_nats")
    assert k1 == pytest.approx(0.0)
    k3 = compute_token_kl_estimator(delta, estimator="schulman_k3_nats")
    expected_k3 = float(
        np.mean([math.exp(-0.5) - 1.0 + 0.5, math.exp(0.5) - 1.0 - 0.5])
    )
    assert k3 == pytest.approx(expected_k3)
    assert k3 >= 0.0

    config = tiny_config(max_seq_len=128)
    policy = ReferenceTransformer(config)
    reference = ReferenceTransformer(config)
    dataset = make_preference_dataset(
        make_curator(),
        dataset_id="kl-ds",
        pairs=(("p1", "say hi", "hi", "no"),),
    )
    contract = build_reference_contract(
        contract_id="dpo-ref-kl",
        dataset=dataset,
        base_weights_sha256=reference.base_weights_sha256,
        reference_checkpoint_id=reference.identity.checkpoint_id,
        reference_checkpoint_revision=reference.identity.checkpoint_revision,
        beta=0.5,
    )
    batch = build_dpo_batch(
        dataset,
        batch_id="kl-batch",
        reference_contract=contract,
        max_seq_len=128,
    )
    collated = collate_dpo_batch(batch)
    absent = compute_dpo_kl_estimate(
        policy, reference, collated, estimator="none"
    )
    assert absent.measured is False
    assert absent.absent_reason == DPO_KL_ABSENT_REASON
    measured_k3 = compute_dpo_kl_estimate(
        policy, reference, collated, estimator="schulman_k3_nats"
    )
    assert measured_k3.measured is True
    assert measured_k3.estimator == "schulman_k3_nats"
    assert measured_k3.units == "nats"
    assert measured_k3.value_nats is not None
    assert measured_k3.value_nats >= -1e-12
    measured_k1 = compute_dpo_kl_estimate(
        policy, reference, collated, estimator="schulman_k1_nats"
    )
    assert measured_k1.measured is True
    assert measured_k1.estimator == "schulman_k1_nats"
    assert measured_k1.units == "nats"
