"""L4 DPO preference optimization method package (M8·2).

Consumes the M8·1 Training Lab contracts without editing M8·1 files:

* :mod:`pairs` — validated preference pairs, prompt-0/response-1 masks, M8·1
  :class:`DPOBatch` construction and split/template-family firewall
  enforcement;
* :mod:`objective` — exact Rafailov et al. (2023) pairwise sigmoid DPO loss,
  hand-computable math helpers, analytical reverse-mode gradients and honest
  measured-vs-absent KL reporting;
* :mod:`trainer` — bounded real tiny-model DPO/LoRA trainer over M8·1
  :class:`TrainingJobRunner`, frozen reference identity/cache, immutable base
  and reference weights, M7·2 manifests, M5·3 contracts, held-out validation
  and delegated promotion/rollback boundaries;
* :mod:`plugin` — the ``dpo`` method plugin registered through M8·1's public
  registry seam;
* :mod:`lesson` — executable training-family DPO lesson registered through
  M5·4's public lesson registry.

Everything is predict-only and safe to import on any host: no module captures a
screen, grants a permission or holds a desktop actuator.
"""

from __future__ import annotations

from pip_workbenches.training.methods.dpo.constants import (
    AXES_EXPLANATION,
    DPO_BETA_IS_MEASURED_KL,
    DPO_BETA_NOTICE,
    DPO_KL_ABSENT_REASON,
    DPO_LOGPROB_AXES,
    DPO_LOGPROB_UNITS,
    DPO_LOSS_DEFINITION,
    DPO_MASK_AXES,
    DPO_MASK_UNITS,
    DPO_METHOD_ID,
    DPO_OBJECTIVE_EXPRESSION,
    DPO_OBJECTIVE_NAME,
    DPO_RESUMABILITY_LIMITS,
    DPO_SEQUENCE_AXES,
    DPO_TOKEN_AXIS,
    KL_ESTIMATOR_NONE,
    KL_ESTIMATOR_SCHULMAN_K1,
    KL_ESTIMATOR_SCHULMAN_K3,
    KL_ESTIMATORS,
    DPOKLReport,
    DPOReferenceError,
    DPOValidationError,
)
from pip_workbenches.training.methods.dpo.lesson import (
    DPO_LESSON_ADAPTER_ID,
    DPO_LESSON_ADAPTER_IDS,
    DPO_LESSON_ID,
    DPO_SAFE_ADAPTER_IDS,
    REFERENCE_DPO_CONFIG,
    REFERENCE_DPO_DECISION_RULE,
    DPOPreferenceLesson,
    build_dpo_lesson,
    export_dpo_lesson_bundle,
    register_dpo_lesson,
)
from pip_workbenches.training.methods.dpo.objective import (
    HAND_COMPUTABLE_DPO_LOGPROBS,
    DPOForwardResult,
    DPOObjectiveResult,
    compute_dpo_gradient,
    compute_dpo_kl_estimate,
    compute_dpo_loss_from_logprobs,
    compute_dpo_objective,
    compute_reference_logprob_cache,
    compute_token_kl_estimator,
    forward_dpo_batch,
    log_softmax,
    per_token_logprobs_from_logits,
    run_hand_computable_dpo_fixture,
    sequence_logprobs_from_logits,
    stable_sigmoid,
)
from pip_workbenches.training.methods.dpo.pairs import (
    REFERENCE_LOGPROB_CACHE_SCHEMA_VERSION,
    CollatedDPOBatch,
    ReferenceLogProbCache,
    ReferenceLogProbCacheEntry,
    TokenizedDPOSequence,
    TokenizedPreferencePair,
    build_dpo_batch,
    build_reference_contract,
    collate_dpo_batch,
    require_preference_dataset,
    tokenize_preference_dataset,
    tokenize_preference_pair,
    validate_preference_dataset,
    validate_preference_pairs,
    validate_reference_contract,
)
from pip_workbenches.training.methods.dpo.plugin import (
    DPOMethodRequest,
    DPOTrainingMethod,
    build_dpo_training_method,
    register_dpo_method,
)
from pip_workbenches.training.methods.dpo.trainer import (
    DPOConfig,
    DPOMode,
    DPOTrainer,
    DPOTrainingOutcome,
    DPOTrainingSummary,
    run_dpo_held_out_validation,
)

__all__: list[str] = [
    "AXES_EXPLANATION",
    "DPO_BETA_IS_MEASURED_KL",
    "DPO_BETA_NOTICE",
    "DPO_KL_ABSENT_REASON",
    "DPO_LESSON_ADAPTER_ID",
    "DPO_LESSON_ADAPTER_IDS",
    "DPO_LESSON_ID",
    "DPO_LOGPROB_AXES",
    "DPO_LOGPROB_UNITS",
    "DPO_LOSS_DEFINITION",
    "DPO_MASK_AXES",
    "DPO_MASK_UNITS",
    "DPO_METHOD_ID",
    "DPO_OBJECTIVE_EXPRESSION",
    "DPO_OBJECTIVE_NAME",
    "DPO_RESUMABILITY_LIMITS",
    "DPO_SAFE_ADAPTER_IDS",
    "DPO_SEQUENCE_AXES",
    "DPO_TOKEN_AXIS",
    "HAND_COMPUTABLE_DPO_LOGPROBS",
    "KL_ESTIMATORS",
    "KL_ESTIMATOR_NONE",
    "KL_ESTIMATOR_SCHULMAN_K1",
    "KL_ESTIMATOR_SCHULMAN_K3",
    "REFERENCE_DPO_CONFIG",
    "REFERENCE_DPO_DECISION_RULE",
    "REFERENCE_LOGPROB_CACHE_SCHEMA_VERSION",
    "CollatedDPOBatch",
    "DPOConfig",
    "DPOForwardResult",
    "DPOKLReport",
    "DPOMethodRequest",
    "DPOMode",
    "DPOObjectiveResult",
    "DPOPreferenceLesson",
    "DPOReferenceError",
    "DPOTrainer",
    "DPOTrainingMethod",
    "DPOTrainingOutcome",
    "DPOTrainingSummary",
    "DPOValidationError",
    "ReferenceLogProbCache",
    "ReferenceLogProbCacheEntry",
    "TokenizedDPOSequence",
    "TokenizedPreferencePair",
    "build_dpo_batch",
    "build_dpo_lesson",
    "build_dpo_training_method",
    "build_reference_contract",
    "collate_dpo_batch",
    "compute_dpo_gradient",
    "compute_dpo_kl_estimate",
    "compute_dpo_loss_from_logprobs",
    "compute_dpo_objective",
    "compute_reference_logprob_cache",
    "compute_token_kl_estimator",
    "export_dpo_lesson_bundle",
    "forward_dpo_batch",
    "log_softmax",
    "per_token_logprobs_from_logits",
    "register_dpo_lesson",
    "register_dpo_method",
    "require_preference_dataset",
    "run_dpo_held_out_validation",
    "run_hand_computable_dpo_fixture",
    "sequence_logprobs_from_logits",
    "stable_sigmoid",
    "tokenize_preference_dataset",
    "tokenize_preference_pair",
    "validate_preference_dataset",
    "validate_preference_pairs",
    "validate_reference_contract",
]
