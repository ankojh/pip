"""Shared DPO contract constants, axes and honest KL reporting (M8·2).

The DPO loss follows Rafailov et al. (2023).  ``beta`` scales the
reference-relative preference objective; it is **not** a measured KL
divergence.  A KL value is reported only when an estimator is explicitly
computed, together with the estimator name and units; otherwise an explicit
``absent_reason`` is recorded.
"""

from __future__ import annotations

import math
from typing import Final, Literal, Self

from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.training.errors import TrainingContractError

DPO_METHOD_ID: Final = "dpo"
DPO_LOSS_DEFINITION: Final = "dpo_sigmoid_pairwise_logratio"
DPO_OBJECTIVE_NAME: Final = "dpo_rafailov_2023_pairwise_sigmoid"
DPO_OBJECTIVE_EXPRESSION: Final = (
    "L_DPO(pi_theta; pi_ref) = "
    "-E_{(x, y_w, y_l)}[ log sigmoid( beta * ( "
    "log pi_theta(y_w|x) - log pi_ref(y_w|x) - "
    "(log pi_theta(y_l|x) - log pi_ref(y_l|x)) ) ) ]"
)
DPO_LOGPROB_AXES: Final = ("batch", "seq")
DPO_MASK_AXES: Final = ("batch", "seq")
DPO_SEQUENCE_AXES: Final = ("chosen_rejected", "batch", "seq")
DPO_TOKEN_AXIS: Final = "vocab"
DPO_LOGPROB_UNITS: Final = "nats"
DPO_MASK_UNITS: Final = "binary_mask"
DPO_BETA_IS_MEASURED_KL: Final = False
DPO_BETA_NOTICE: Final = (
    "beta scales the reference-relative preference objective and is NOT a "
    "measured KL divergence."
)
DPO_KL_ABSENT_REASON: Final = (
    "KL divergence was not explicitly computed; beta is not a measured KL value"
)
KL_ESTIMATOR_NONE: Final = "none"
KL_ESTIMATOR_SCHULMAN_K1: Final = "schulman_k1_nats"
KL_ESTIMATOR_SCHULMAN_K3: Final = "schulman_k3_nats"
KL_ESTIMATORS: Final = (
    KL_ESTIMATOR_SCHULMAN_K1,
    KL_ESTIMATOR_SCHULMAN_K3,
)
DPO_RESUMABILITY_LIMITS: Final = (
    "Resume requires identical dataset canonical SHA-256, base weights SHA-256, "
    "frozen reference contract, loss definition, beta, DPO config and model architecture.",
    "Checkpoint tensors and optimizer moments are exact for the declared NumPy "
    "dtype; cross-dtype or cross-runtime resume is not claimed.",
    "RNG state is resumable only for NumPy PCG64 via bit_generator.state JSON.",
    "Sampler cursor resumes the recorded epoch/cursor/order; dataset mutation or "
    "reordering is rejected by the dataset content hash.",
    "PAUSED/STOPPED/BUDGET_EXHAUSTED runs keep the last atomic checkpoint; partial "
    "weight artifacts are not exported until a run completes.",
    "The frozen reference model is never optimized; reference log-prob caches are "
    "bound to (reference_checkpoint_hash, tokenizer_id, dataset_sha256).",
)


class DPOKLReport(StrictModel):
    """Explicit honest record of measured KL or why it is absent."""

    schema_version: Literal["m8.2.dpo_kl_report.v1"] = "m8.2.dpo_kl_report.v1"
    measured: bool
    estimator: str | None = Field(default=None, min_length=1, max_length=64)
    value_nats: float | None = None
    units: Literal["nats"] | None = None
    absent_reason: str | None = Field(default=None, min_length=1, max_length=500)

    @model_validator(mode="after")
    def _measurement_is_explicit(self) -> Self:
        if self.measured:
            if self.estimator is None or self.units is None:
                raise ValueError(
                    "measured KL requires an estimator name and explicit units"
                )
            if self.value_nats is None or not math.isfinite(self.value_nats):
                raise ValueError("measured KL requires a finite value_nats")
            if self.absent_reason is not None:
                raise ValueError("measured KL must not carry an absent_reason")
        else:
            if self.estimator is not None or self.units is not None:
                raise ValueError("unmeasured KL must not declare estimator or units")
            if self.value_nats is not None:
                raise ValueError("unmeasured KL must not declare a numeric value")
            if self.absent_reason is None or not self.absent_reason.strip():
                raise ValueError("unmeasured KL requires an explicit absent_reason")
        return self

    @property
    def value(self) -> float | None:
        """Alias for :attr:`value_nats`."""

        return self.value_nats

    @classmethod
    def absent(cls, reason: str = DPO_KL_ABSENT_REASON) -> DPOKLReport:
        """Record explicitly that KL was not measured."""

        return cls(measured=False, absent_reason=reason)

    @classmethod
    def measured_value(
        cls,
        *,
        estimator: str,
        value_nats: float,
        units: Literal["nats"] = "nats",
    ) -> DPOKLReport:
        """Record a KL value only with its explicit estimator and units."""

        return cls(
            measured=True,
            estimator=estimator,
            value_nats=float(value_nats),
            units=units,
            absent_reason=None,
        )


class DPOValidationError(TrainingContractError):
    """A preference pair/batch or DPO request is incomplete, swapped or invalid."""


class DPOReferenceError(TrainingContractError):
    """A frozen reference identity or reference log-prob cache binding is invalid."""


AXES_EXPLANATION: Final = {
    "logprob_axes": DPO_LOGPROB_AXES,
    "mask_axes": DPO_MASK_AXES,
    "sequence_axes": DPO_SEQUENCE_AXES,
    "token_axis": DPO_TOKEN_AXIS,
    "units": DPO_LOGPROB_UNITS,
    "mask_units": DPO_MASK_UNITS,
}

__all__ = [
    "AXES_EXPLANATION",
    "DPO_BETA_IS_MEASURED_KL",
    "DPO_BETA_NOTICE",
    "DPO_KL_ABSENT_REASON",
    "DPO_LOGPROB_AXES",
    "DPO_LOGPROB_UNITS",
    "DPO_LOSS_DEFINITION",
    "DPO_MASK_AXES",
    "DPO_MASK_UNITS",
    "DPO_METHOD_ID",
    "DPO_OBJECTIVE_EXPRESSION",
    "DPO_OBJECTIVE_NAME",
    "DPO_RESUMABILITY_LIMITS",
    "DPO_SEQUENCE_AXES",
    "DPO_TOKEN_AXIS",
    "KL_ESTIMATORS",
    "KL_ESTIMATOR_NONE",
    "KL_ESTIMATOR_SCHULMAN_K1",
    "KL_ESTIMATOR_SCHULMAN_K3",
    "DPOKLReport",
    "DPOReferenceError",
    "DPOValidationError",
]
