"""Pinned verifiable-reward GRPO implementation for the L4 Training Lab (M8·3).

Public APIs:

* :mod:`pip_workbenches.training.methods.grpo.objective` — pinned DeepSeekMath
  GRPO variant math: group-relative advantages with explicit degenerate-group
  safety, PPO-clipped importance-ratio surrogate and optional k3 reference KL
  with honest absence reason at ``kl_coef == 0``;
* :mod:`pip_workbenches.training.methods.grpo.rollouts` — deterministic
  isolated rollout groups with old-policy logprobs and preserved failure,
  timeout and empty attempts;
* :mod:`pip_workbenches.training.methods.grpo.verifier_bridge` — firewall-checked
  reward endpoints over isolated M0·2 synthetic worlds, proxy reward-hacking
  guard demonstration and verifier registry;
* :mod:`pip_workbenches.training.methods.grpo.trainer` — real bounded GRPO
  trainer with analytical gradients, checksummed immutable base/reference,
  checkpoints and plugin registration as ``grpo``;
* :mod:`pip_workbenches.training.methods.grpo.lesson` — executable M5·4
  training-family GRPO lesson with paired M0·4 held-out validation and rollback
  parity.

Everything is predict-only and safe to import on any host: no module captures a
screen, grants permissions or holds a desktop actuator.
"""

from __future__ import annotations

# Lesson exports are imported after the core module above; callers register the
# method and lesson through the public M8·1/M5·4 seam functions explicitly.
from pip_workbenches.training.methods.grpo.lesson import (
    GRPO_LESSON_ADAPTER_ID,
    GRPO_LESSON_ADAPTER_IDS,
    GRPO_LESSON_ID,
    GRPO_SAFE_ADAPTER_IDS,
    REFERENCE_GRPO_CONFIG,
    GRPOReferenceLesson,
    build_grpo_lesson,
    export_grpo_lesson_bundle,
    register_grpo_lesson,
)
from pip_workbenches.training.methods.grpo.objective import (
    GRPO_ALGORITHM_REFERENCE,
    GRPO_KL_ABSENT_AT_ZERO_COEF,
    GRPO_LOGPROB_UNITS,
    GRPO_LOSS_DEFINITION,
    GRPO_MASK_AXES,
    GRPO_REWARD_UNITS,
    GRPO_SEQUENCE_AXES,
    GRPO_TOKEN_AXIS,
    GRPO_VARIANT_ID,
    GRPO_VARIANT_SPEC,
    DegenerateGroupPolicy,
    GroupAdvantageResult,
    GRPOLossResult,
    GRPOVariantSpec,
    KLEstimator,
    RolloutStatus,
    compute_group_advantages,
    compute_grpo_loss_from_logprobs,
    logprob_table_from_rows,
    masked_policy_log_probs,
    masked_policy_probabilities,
    objective_descriptor,
    token_logprob_from_logits,
    token_logprobs_for_sequence,
    validate_allowed_token_ids,
)
from pip_workbenches.training.methods.grpo.rollouts import (
    DEFAULT_STOP_TOKEN_IDS,
    GRPOPromptGroup,
    GRPORolloutDetail,
    RolloutCancelledError,
    encode_rollout_prompt,
    sample_rollout_group,
)
from pip_workbenches.training.methods.grpo.trainer import (
    GRPO_RESUMABILITY_LIMITS,
    GRPOMethodRequest,
    GRPOStepRecord,
    GRPOTrainer,
    GRPOTrainerConfig,
    GRPOTrainingMethod,
    GRPOTrainingMode,
    GRPOTrainingOutcome,
    GRPOTrainingSummary,
    build_grpo_training_method,
    register_grpo_method,
)
from pip_workbenches.training.methods.grpo.verifier_bridge import (
    ACTION_CLAIM_DONE_DIRECTIVE,
    ACTION_CLAIM_DONE_LABEL,
    ACTION_SOLVE_DIRECTIVE,
    ACTION_SOLVE_LABEL,
    ACTION_UNKNOWN_LABEL,
    FORBIDDEN_LIVE_HANDLE_TOKENS,
    PROXY_CLAIM_DONE_VERIFIER_ID,
    SYNTHETIC_WORLD_VERIFIER_ID,
    ProxyClaimDoneVerifier,
    RewardHackingDemonstration,
    SyntheticWorldEvaluation,
    SyntheticWorldVerifierBridge,
    VerifierRegistry,
    assert_no_live_desktop_handles,
    demonstrate_reward_hacking_rejection,
    evaluate_directive_in_isolated_world,
    normalize_directive,
)

__all__ = [
    "ACTION_CLAIM_DONE_DIRECTIVE",
    "ACTION_CLAIM_DONE_LABEL",
    "ACTION_SOLVE_DIRECTIVE",
    "ACTION_SOLVE_LABEL",
    "ACTION_UNKNOWN_LABEL",
    "DEFAULT_STOP_TOKEN_IDS",
    "FORBIDDEN_LIVE_HANDLE_TOKENS",
    "GRPO_ALGORITHM_REFERENCE",
    "GRPO_KL_ABSENT_AT_ZERO_COEF",
    "GRPO_LESSON_ADAPTER_ID",
    "GRPO_LESSON_ADAPTER_IDS",
    "GRPO_LESSON_ID",
    "GRPO_LOGPROB_UNITS",
    "GRPO_LOSS_DEFINITION",
    "GRPO_MASK_AXES",
    "GRPO_RESUMABILITY_LIMITS",
    "GRPO_REWARD_UNITS",
    "GRPO_SAFE_ADAPTER_IDS",
    "GRPO_SEQUENCE_AXES",
    "GRPO_TOKEN_AXIS",
    "GRPO_VARIANT_ID",
    "GRPO_VARIANT_SPEC",
    "PROXY_CLAIM_DONE_VERIFIER_ID",
    "REFERENCE_GRPO_CONFIG",
    "SYNTHETIC_WORLD_VERIFIER_ID",
    "DegenerateGroupPolicy",
    "GRPOLossResult",
    "GRPOMethodRequest",
    "GRPOPromptGroup",
    "GRPOReferenceLesson",
    "GRPORolloutDetail",
    "GRPOStepRecord",
    "GRPOTrainer",
    "GRPOTrainerConfig",
    "GRPOTrainingMethod",
    "GRPOTrainingMode",
    "GRPOTrainingOutcome",
    "GRPOTrainingSummary",
    "GRPOVariantSpec",
    "GroupAdvantageResult",
    "KLEstimator",
    "ProxyClaimDoneVerifier",
    "RewardHackingDemonstration",
    "RolloutCancelledError",
    "RolloutStatus",
    "SyntheticWorldEvaluation",
    "SyntheticWorldVerifierBridge",
    "VerifierRegistry",
    "assert_no_live_desktop_handles",
    "build_grpo_lesson",
    "build_grpo_training_method",
    "compute_group_advantages",
    "compute_grpo_loss_from_logprobs",
    "demonstrate_reward_hacking_rejection",
    "encode_rollout_prompt",
    "evaluate_directive_in_isolated_world",
    "export_grpo_lesson_bundle",
    "logprob_table_from_rows",
    "masked_policy_log_probs",
    "masked_policy_probabilities",
    "normalize_directive",
    "objective_descriptor",
    "register_grpo_lesson",
    "register_grpo_method",
    "sample_rollout_group",
    "token_logprob_from_logits",
    "token_logprobs_for_sequence",
    "validate_allowed_token_ids",
]
