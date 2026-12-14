"""Gradient and saliency attribution for a named target/foil logit objective (M7·1).

Consumes the M5·3 ``GradientContext`` through the session lifecycle and computes
exact analytical reverse-mode gradients for
``logit[position, target] - logit[position, foil]``: input-embedding gradients,
``grad * input`` saliency and activation-site gradient attribution. Each capture
is stored behind bounded M5·3 tensor handles and central finite differences
verify the analytical gradients on the actual checkpoint.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    CaptureBudgetSnapshot,
    CaptureRecord,
    ForwardSnapshot,
    capture_forward,
)
from pip_workbenches.llm_internals.model_math import (
    axes_for_site,
    resolve_answer_position,
)
from pip_workbenches.session.parity import (
    ParityTolerance,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    FloatArray,
    ReferenceTransformerConfig,
    activatable_sites,
)
from pip_workbenches.session.session import ModelSession

GRADIENT_API_VERSION: Final = "m7.1.gradients.v1"
GRADIENT_SCOPE_NOTE: Final = (
    "exact analytical reverse-mode gradients on the local reference transformer; "
    "saliency = gradient * input at the input embedding; attribution does not prove "
    "causal mechanism and is never evidence about a closed model's hidden internals"
)


class GradientFiniteDifferenceCheck(StrictModel):
    """Central finite-difference verification of one analytical gradient entry."""

    name: str = Field(min_length=1, max_length=128)
    passed: bool
    analytic: float
    finite_difference: float
    abs_error: float = Field(ge=0.0)
    rel_error: float = Field(ge=0.0)
    step: float = Field(gt=0.0)
    tolerance: ParityTolerance
    detail: str = Field(min_length=1, max_length=1_000)

    def descriptor(self) -> dict[str, object]:
        return {
            **self.model_dump(mode="json"),
            "tolerance": self.tolerance.model_dump(mode="json"),
        }


class PositionSaliency(StrictModel):
    """Per-token-position gradient and saliency norms."""

    position: int = Field(ge=0)
    token_id: int = Field(ge=0)
    gradient_l2_norm: float = Field(ge=0.0)
    input_l2_norm: float = Field(ge=0.0)
    saliency_l2_norm: float = Field(ge=0.0)

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class SaliencyDimension(StrictModel):
    """One embedding dimension at the objective position."""

    dimension: int = Field(ge=0)
    gradient: float
    input: float
    saliency: float

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class ActivationGradientSite(StrictModel):
    """Gradient attribution captured for one named activation site."""

    site: str = Field(min_length=1, max_length=128)
    capture: CaptureRecord
    gradient_l2_norm: float = Field(ge=0.0)
    position_gradient_l2_norm: float = Field(ge=0.0)
    position_max_abs_gradient: float = Field(ge=0.0)

    def descriptor(self) -> dict[str, object]:
        return {
            "site": self.site,
            "capture": self.capture.descriptor(),
            "gradient_l2_norm": self.gradient_l2_norm,
            "position_gradient_l2_norm": self.position_gradient_l2_norm,
            "position_max_abs_gradient": self.position_max_abs_gradient,
        }


class GradientAttributionResult(StrictModel):
    """Complete gradient/saliency attribution result with captures and verification."""

    api_version: str = GRADIENT_API_VERSION
    token_ids: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    position: int = Field(ge=0)
    target_token_id: int = Field(ge=0)
    foil_token_id: int = Field(ge=0)
    objective: str = Field(min_length=1, max_length=300)
    baseline_margin: float
    baseline_forward: ForwardSnapshot
    input_embedding_gradient_capture: CaptureRecord
    saliency_capture: CaptureRecord
    activation_gradients: tuple[ActivationGradientSite, ...] = Field(
        default_factory=tuple, max_length=256
    )
    saliency_l2_norm: float = Field(ge=0.0)
    top_positions: tuple[PositionSaliency, ...] = Field(min_length=1, max_length=64)
    top_dimensions_at_position: tuple[SaliencyDimension, ...] = Field(
        min_length=1, max_length=64
    )
    finite_difference_checks: tuple[GradientFiniteDifferenceCheck, ...] = Field(
        min_length=1, max_length=16
    )
    all_finite_difference_checks_passed: bool
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    measurement: dict[str, Any] | None = None
    scope_note: str = GRADIENT_SCOPE_NOTE

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "token_ids": list(self.token_ids),
            "position": self.position,
            "target_token_id": self.target_token_id,
            "foil_token_id": self.foil_token_id,
            "objective": self.objective,
            "baseline_margin": self.baseline_margin,
            "baseline_forward": self.baseline_forward.descriptor(),
            "input_embedding_gradient_capture": (
                self.input_embedding_gradient_capture.descriptor()
            ),
            "saliency_capture": self.saliency_capture.descriptor(),
            "activation_gradients": [
                item.descriptor() for item in self.activation_gradients
            ],
            "saliency_l2_norm": self.saliency_l2_norm,
            "top_positions": [item.descriptor() for item in self.top_positions],
            "top_dimensions_at_position": [
                item.descriptor() for item in self.top_dimensions_at_position
            ],
            "finite_difference_checks": [
                item.descriptor() for item in self.finite_difference_checks
            ],
            "all_finite_difference_checks_passed": (
                self.all_finite_difference_checks_passed
            ),
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
            "measurement": self.measurement,
            "scope_note": self.scope_note,
        }


class GradientAttributor:
    """Exact input-embedding and activation-site gradient attribution."""

    def __init__(
        self,
        session: ModelSession,
        *,
        budget: CaptureBudget | None = None,
        measure_peak: bool = True,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("gradient attribution requires an isolated session")
        self._session = session
        self._budget = (
            budget if budget is not None else CaptureBudget(dtype=session.identity.dtype)
        )
        self._measure_peak = measure_peak

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    def available_activation_sites(self) -> tuple[str, ...]:
        """Named sites whose activation gradients the reference backward provides."""

        return tuple(
            site
            for site in activatable_sites(self.config)
            if not site.endswith(".attn_pattern")
        )

    def _objective_with_edits(
        self,
        token_ids: tuple[int, ...],
        *,
        position: int,
        target_token_id: int,
        foil_token_id: int,
        edits: Sequence[ActivationEdit],
    ) -> float:
        result = self._session.forward(token_ids, edits=tuple(edits))
        try:
            logits = self._session.read_tensor(result.raw_logits_handle)
            return float(
                logits[0, position, target_token_id]
                - logits[0, position, foil_token_id]
            )
        finally:
            self._session.release_handle(result.raw_logits_handle)
            self._session.release_handle(result.constrained_logits_handle)
            for handle in result.tap_handles.values():
                self._session.release_handle(handle)

    def _finite_difference_check(
        self,
        *,
        name: str,
        site: str,
        token_ids: tuple[int, ...],
        position: int,
        target_token_id: int,
        foil_token_id: int,
        analytic_gradient: FloatArray,
        dimension: int,
        dtype: npt.DTypeLike,
        tolerance: ParityTolerance,
    ) -> GradientFiniteDifferenceCheck:
        analytic = float(analytic_gradient[0, position, dimension])
        step = 1e-6 if self._session.identity.dtype.value == "float64" else 2e-3
        d_model = self.config.d_model
        plus = np.zeros((1, 1, d_model), dtype=dtype)
        minus = np.zeros((1, 1, d_model), dtype=dtype)
        plus[0, 0, dimension] = step
        minus[0, 0, dimension] = -step
        f_plus = self._objective_with_edits(
            token_ids,
            position=position,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            edits=(ActivationEdit.add(site, plus, positions=(position,)),),
        )
        f_minus = self._objective_with_edits(
            token_ids,
            position=position,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            edits=(ActivationEdit.add(site, minus, positions=(position,)),),
        )
        finite_difference = (f_plus - f_minus) / (2.0 * step)
        abs_error = abs(analytic - finite_difference)
        rel_error = abs_error / max(1.0, abs(finite_difference))
        allowed_abs = max(1e-4, tolerance.max_abs_error * 1e4)
        passed = abs_error <= allowed_abs or rel_error <= 1e-3
        return GradientFiniteDifferenceCheck(
            name=name,
            passed=passed,
            analytic=analytic,
            finite_difference=finite_difference,
            abs_error=abs_error,
            rel_error=rel_error,
            step=step,
            tolerance=tolerance,
            detail=(
                f"central difference at {site} position {position} dim {dimension}: "
                f"analytic={analytic:.6e} fd={finite_difference:.6e} "
                f"abs_error={abs_error:.3e} rel_error={rel_error:.3e} "
                f"allowed_abs={allowed_abs:.3e}"
            ),
        )

    def attribute(
        self,
        token_ids: Sequence[int],
        *,
        target_token_id: int,
        foil_token_id: int,
        position: int | None = None,
        activation_sites: Sequence[str] = (),
        top_k: int = 5,
        verify_finite_differences: bool = True,
    ) -> GradientAttributionResult:
        """Attribute a target-minus-foil logit objective at one token position."""

        if self._measure_peak:
            result, measurement = self._budget.measure(
                lambda: self._attribute_impl(
                    token_ids,
                    target_token_id=target_token_id,
                    foil_token_id=foil_token_id,
                    position=position,
                    activation_sites=activation_sites,
                    top_k=top_k,
                    verify_finite_differences=verify_finite_differences,
                )
            )
            return result.model_copy(
                update={"measurement": dict(measurement.descriptor())}
            )
        return self._attribute_impl(
            token_ids,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            position=position,
            activation_sites=activation_sites,
            top_k=top_k,
            verify_finite_differences=verify_finite_differences,
        )

    def _attribute_impl(
        self,
        token_ids: Sequence[int],
        *,
        target_token_id: int,
        foil_token_id: int,
        position: int | None,
        activation_sites: Sequence[str],
        top_k: int,
        verify_finite_differences: bool,
    ) -> GradientAttributionResult:
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        config = self.config
        for token_id in (target_token_id, foil_token_id):
            if not 0 <= token_id < config.vocab_size:
                raise ValueError(f"token id {token_id} outside model vocabulary")
        if target_token_id == foil_token_id:
            raise ValueError("target and foil token ids must differ")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        resolved_position = resolve_answer_position(position, len(token_tuple))
        allowed_sites = self.available_activation_sites()
        requested_sites = tuple(dict.fromkeys(str(site) for site in activation_sites))
        invalid = [site for site in requested_sites if site not in allowed_sites]
        if invalid:
            raise ValueError(
                f"activation sites without gradient attribution support: {invalid!r}"
            )
        baseline = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=("embedding",),
            label="gradient_baseline",
        )
        raw_logits = np.asarray(
            self._budget.read(baseline.logits_capture), dtype=np.float64
        )
        embedding_capture = baseline.capture_for("embedding")
        input_embedding = np.asarray(
            self._budget.read(embedding_capture), dtype=np.float64
        )
        baseline_margin = float(
            raw_logits[0, resolved_position, target_token_id]
            - raw_logits[0, resolved_position, foil_token_id]
        )
        upstream = np.zeros_like(
            self._budget.read(baseline.logits_capture), dtype=config.np_dtype
        )
        upstream[0, resolved_position, target_token_id] = 1.0
        upstream[0, resolved_position, foil_token_id] = -1.0
        with self._session.gradient_context(taps=requested_sites) as context:
            gradient = context.backward_from_logits(token_tuple, upstream)
        input_gradient = np.asarray(
            gradient.input_embedding_gradients, dtype=np.float64
        )
        saliency = input_gradient * input_embedding
        gradient_capture = self._budget.capture(
            "input_embedding_gradient",
            np.asarray(gradient.input_embedding_gradients, dtype=config.np_dtype),
            axes=("batch", "seq", "d_model"),
        )
        saliency_capture = self._budget.capture(
            "input_embedding_saliency",
            np.asarray(saliency, dtype=config.np_dtype),
            axes=("batch", "seq", "d_model"),
        )
        activation_sites_result: list[ActivationGradientSite] = []
        for site in requested_sites:
            site_gradient = gradient.activation_gradients.get(site)
            if site_gradient is None:
                raise ValueError(
                    f"gradient context returned no activation gradient for {site!r}"
                )
            site_array = np.asarray(site_gradient)
            capture = self._budget.capture(
                f"activation_gradient.{site}",
                site_array,
                axes=axes_for_site(site),
            )
            activation_sites_result.append(
                ActivationGradientSite(
                    site=site,
                    capture=capture,
                    gradient_l2_norm=float(np.linalg.norm(site_array)),
                    position_gradient_l2_norm=float(
                        np.linalg.norm(site_array[0, resolved_position, :])
                    ),
                    position_max_abs_gradient=float(
                        np.max(np.abs(site_array[0, resolved_position, :]))
                    ),
                )
            )
        tolerance = tolerance_for(self._session.identity.dtype)
        position_scores: list[PositionSaliency] = []
        for pos in range(len(token_tuple)):
            gradient_vec = input_gradient[0, pos, :]
            input_vec = input_embedding[0, pos, :]
            saliency_vec = saliency[0, pos, :]
            position_scores.append(
                PositionSaliency(
                    position=pos,
                    token_id=token_tuple[pos],
                    gradient_l2_norm=float(np.linalg.norm(gradient_vec)),
                    input_l2_norm=float(np.linalg.norm(input_vec)),
                    saliency_l2_norm=float(np.linalg.norm(saliency_vec)),
                )
            )
        top_positions = tuple(
            sorted(
                position_scores,
                key=lambda item: (-item.saliency_l2_norm, item.position),
            )[: max(1, min(top_k, len(position_scores)))]
        )
        position_saliency = saliency[0, resolved_position, :]
        position_gradient = input_gradient[0, resolved_position, :]
        position_input = input_embedding[0, resolved_position, :]
        dimension_order = np.argsort(-np.abs(position_saliency), kind="stable")[
            : max(1, min(top_k, config.d_model))
        ]
        top_dimensions = tuple(
            SaliencyDimension(
                dimension=int(dimension),
                gradient=float(position_gradient[int(dimension)]),
                input=float(position_input[int(dimension)]),
                saliency=float(position_saliency[int(dimension)]),
            )
            for dimension in dimension_order
        )
        checks: list[GradientFiniteDifferenceCheck] = []
        if verify_finite_differences:
            input_dimension = int(
                np.argmax(np.abs(input_gradient[0, resolved_position, :]))
            )
            checks.append(
                self._finite_difference_check(
                    name="input_embedding",
                    site="embedding",
                    token_ids=token_tuple,
                    position=resolved_position,
                    target_token_id=target_token_id,
                    foil_token_id=foil_token_id,
                    analytic_gradient=gradient.input_embedding_gradients,
                    dimension=input_dimension,
                    dtype=config.np_dtype,
                    tolerance=tolerance,
                )
            )
            if requested_sites:
                site = requested_sites[0]
                site_gradient = np.asarray(gradient.activation_gradients[site])
                site_dimension = int(
                    np.argmax(np.abs(site_gradient[0, resolved_position, :]))
                )
                checks.append(
                    self._finite_difference_check(
                        name=f"activation:{site}",
                        site=site,
                        token_ids=token_tuple,
                        position=resolved_position,
                        target_token_id=target_token_id,
                        foil_token_id=foil_token_id,
                        analytic_gradient=site_gradient,
                        dimension=site_dimension,
                        dtype=config.np_dtype,
                        tolerance=tolerance,
                    )
                )
        if not checks:
            # Keep the contract that every attribution carries at least one check
            # descriptor only when verification was explicitly skipped: report the
            # zero step check as failed/not-run with an explicit detail.
            raise ValueError(
                "finite-difference verification is required for gradient attribution evidence"
            )
        return GradientAttributionResult(
            token_ids=token_tuple,
            position=resolved_position,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            objective=(
                f"logit[{resolved_position}, {target_token_id}] - "
                f"logit[{resolved_position}, {foil_token_id}]"
            ),
            baseline_margin=baseline_margin,
            baseline_forward=baseline,
            input_embedding_gradient_capture=gradient_capture,
            saliency_capture=saliency_capture,
            activation_gradients=tuple(activation_sites_result),
            saliency_l2_norm=float(np.linalg.norm(saliency)),
            top_positions=top_positions,
            top_dimensions_at_position=top_dimensions,
            finite_difference_checks=tuple(checks),
            all_finite_difference_checks_passed=all(
                check.passed for check in checks
            ),
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
            measurement=baseline.measurement,
        )


__all__ = [
    "GRADIENT_API_VERSION",
    "GRADIENT_SCOPE_NOTE",
    "ActivationGradientSite",
    "GradientAttributionResult",
    "GradientAttributor",
    "GradientFiniteDifferenceCheck",
    "PositionSaliency",
    "SaliencyDimension",
]
