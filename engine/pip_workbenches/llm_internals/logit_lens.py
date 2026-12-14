"""Baseline logit lens over intermediate residual streams (M7·1).

Projects each layer's captured ``resid_post`` stream through the checkpoint's
final layer norm and LM head and reports layer-by-layer token probabilities and
the ``logit[target] - logit[foil]`` margin trajectory. This is intentionally a
*baseline* logit lens only: tuned-lens learned translators, SAE feature probes
and architecture-specific extensions belong to M7·4 and are explicitly not
implemented or advertised here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np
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
    layernorm_forward,
    resolve_answer_position,
    softmax_rows,
)
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    FloatArray,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSession

LOGIT_LENS_API_VERSION: Final = "m7.1.baseline-logit-lens.v1"
LOGIT_LENS_SCOPE_NOTE: Final = (
    "baseline logit lens only: intermediate residual streams are projected through "
    "the final layer norm and LM head; tuned lens and SAE feature probes belong to "
    "M7·4 and are not implemented or advertised by this M7·1 core"
)


class LensTokenProbability(StrictModel):
    """One ranked next-token probability at a lens layer."""

    rank: int = Field(ge=1)
    token_id: int = Field(ge=0)
    probability: float = Field(ge=0.0, le=1.0)

    def descriptor(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class LogitLensLayer(StrictModel):
    """Baseline logit-lens readout for one intermediate residual layer."""

    layer_index: int = Field(ge=0)
    layer_name: str = Field(min_length=1, max_length=128)
    residual_capture: CaptureRecord
    logits_capture: CaptureRecord
    top_tokens: tuple[LensTokenProbability, ...] = Field(min_length=1, max_length=64)
    target_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    foil_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    target_minus_foil_margin: float | None = None
    max_probability: float = Field(ge=0.0, le=1.0)
    entropy_nats: float = Field(ge=0.0)

    def descriptor(self) -> dict[str, object]:
        return {
            "layer_index": self.layer_index,
            "layer_name": self.layer_name,
            "residual_capture": self.residual_capture.descriptor(),
            "logits_capture": self.logits_capture.descriptor(),
            "top_tokens": [token.descriptor() for token in self.top_tokens],
            "target_probability": self.target_probability,
            "foil_probability": self.foil_probability,
            "target_minus_foil_margin": self.target_minus_foil_margin,
            "max_probability": self.max_probability,
            "entropy_nats": self.entropy_nats,
        }


class LogitLensResult(StrictModel):
    """Layer-by-layer baseline logit-lens trajectory with bounded captures."""

    api_version: str = LOGIT_LENS_API_VERSION
    token_ids: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    position: int = Field(ge=0)
    target_token_id: int | None = Field(default=None, ge=0)
    foil_token_id: int | None = Field(default=None, ge=0)
    layers: tuple[LogitLensLayer, ...] = Field(min_length=1, max_length=64)
    margin_trajectory: tuple[float, ...] = Field(default_factory=tuple, max_length=64)
    final_lens_matches_raw_logits: ArrayComparison
    forward_snapshot: ForwardSnapshot
    dtype: str
    tolerance: ParityTolerance
    budget: CaptureBudgetSnapshot
    measurement: dict[str, Any] | None = None
    tuned_lens_implemented: bool = False
    sae_feature_probes_implemented: bool = False
    scope_note: str = LOGIT_LENS_SCOPE_NOTE

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "token_ids": list(self.token_ids),
            "position": self.position,
            "target_token_id": self.target_token_id,
            "foil_token_id": self.foil_token_id,
            "layers": [layer.descriptor() for layer in self.layers],
            "margin_trajectory": list(self.margin_trajectory),
            "final_lens_matches_raw_logits": (
                self.final_lens_matches_raw_logits.model_dump(mode="json")
            ),
            "forward_snapshot": self.forward_snapshot.descriptor(),
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget.descriptor(),
            "measurement": self.measurement,
            "tuned_lens_implemented": self.tuned_lens_implemented,
            "sae_feature_probes_implemented": self.sae_feature_probes_implemented,
            "scope_note": self.scope_note,
        }


class BaselineLogitLens:
    """Baseline intermediate-layer logit lens on the M5·3 reference model."""

    def __init__(
        self,
        session: ModelSession,
        *,
        budget: CaptureBudget | None = None,
        measure_peak: bool = True,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("logit lens requires an isolated predict-only session")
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

    def _project_residual(
        self,
        residual: np.ndarray[Any, Any],
        params: Any,
        config: ReferenceTransformerConfig,
    ) -> FloatArray:
        weight = np.asarray(params["ln_final.weight"], dtype=config.np_dtype)
        bias = np.asarray(params["ln_final.bias"], dtype=config.np_dtype)
        normed = layernorm_forward(
            residual.astype(config.np_dtype, copy=False),
            weight,
            bias,
            config.layer_norm_eps,
        )
        if config.tie_embeddings:
            lm_head = np.asarray(params["wte"], dtype=config.np_dtype).T
        else:
            lm_head = np.asarray(params["lm_head.weight"], dtype=config.np_dtype)
        logits = normed @ lm_head
        return np.asarray(logits, dtype=config.np_dtype)

    def run(
        self,
        token_ids: Sequence[int],
        *,
        position: int | None = None,
        target_token_id: int | None = None,
        foil_token_id: int | None = None,
        top_k: int = 5,
    ) -> LogitLensResult:
        """Compute layer-by-layer baseline logit-lens probabilities and margin."""

        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        if (target_token_id is None) != (foil_token_id is None):
            raise ValueError("provide both target_token_id and foil_token_id or neither")
        config = self.config
        if top_k < 1 or top_k > config.vocab_size:
            raise ValueError("top_k must be within 1..vocab_size")
        for token_id in (target_token_id, foil_token_id):
            if token_id is not None and not 0 <= token_id < config.vocab_size:
                raise ValueError(f"token id {token_id} outside model vocabulary")
        if target_token_id is not None and foil_token_id is not None and (
            target_token_id == foil_token_id
        ):
            raise ValueError("target and foil token ids must differ")
        resolved_position = resolve_answer_position(position, len(token_tuple))
        sites = tuple(f"blocks.{layer}.resid_post" for layer in range(config.n_layers))
        snapshot = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            taps=sites,
            label="baseline_logit_lens",
            measure_peak=self._measure_peak,
        )
        params = self._session.backend.parameters
        raw_logits = self._budget.read(snapshot.logits_capture)
        tolerance = tolerance_for(self._session.identity.dtype)
        layers: list[LogitLensLayer] = []
        margins: list[float] = []
        last_lens_logits: np.ndarray[Any, Any] | None = None
        for layer_index in range(config.n_layers):
            site = sites[layer_index]
            residual_capture = snapshot.capture_for(site)
            residual = self._budget.read(residual_capture)
            window = residual[:, resolved_position : resolved_position + 1, :]
            lens_logits = self._project_residual(window, params, config)
            logits_capture = self._budget.capture(
                f"logit_lens.layer.{layer_index}.logits",
                lens_logits,
                axes=("batch", "seq", "vocab"),
            )
            last_lens_logits = lens_logits
            vector = np.asarray(lens_logits[0, 0, :], dtype=np.float64)
            probs = np.asarray(softmax_rows(vector), dtype=np.float64)
            order = np.argsort(-probs, kind="stable")[:top_k]
            top_tokens = tuple(
                LensTokenProbability(
                    rank=rank + 1,
                    token_id=int(token_id),
                    probability=min(1.0, max(0.0, float(probs[int(token_id)]))),
                )
                for rank, token_id in enumerate(order)
            )
            clipped = np.clip(probs, 1e-300, 1.0)
            entropy = float(-np.sum(probs * np.log(clipped)))
            target_prob: float | None = None
            foil_prob: float | None = None
            margin: float | None = None
            if target_token_id is not None and foil_token_id is not None:
                target_prob = float(probs[target_token_id])
                foil_prob = float(probs[foil_token_id])
                margin = float(vector[target_token_id] - vector[foil_token_id])
                margins.append(margin)
            layers.append(
                LogitLensLayer(
                    layer_index=layer_index,
                    layer_name=site,
                    residual_capture=residual_capture,
                    logits_capture=logits_capture,
                    top_tokens=top_tokens,
                    target_probability=target_prob,
                    foil_probability=foil_prob,
                    target_minus_foil_margin=margin,
                    max_probability=min(1.0, max(0.0, float(probs[int(order[0])]))),
                    entropy_nats=max(0.0, entropy),
                )
            )
        assert last_lens_logits is not None
        final_comparison = compare_arrays(
            last_lens_logits,
            raw_logits[:, resolved_position : resolved_position + 1, :],
            tolerance,
        )
        return LogitLensResult(
            token_ids=token_tuple,
            position=resolved_position,
            target_token_id=target_token_id,
            foil_token_id=foil_token_id,
            layers=tuple(layers),
            margin_trajectory=tuple(margins),
            final_lens_matches_raw_logits=final_comparison,
            forward_snapshot=snapshot,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot(),
            measurement=snapshot.measurement,
        )


__all__ = [
    "LOGIT_LENS_API_VERSION",
    "LOGIT_LENS_SCOPE_NOTE",
    "BaselineLogitLens",
    "LensTokenProbability",
    "LogitLensLayer",
    "LogitLensResult",
]
