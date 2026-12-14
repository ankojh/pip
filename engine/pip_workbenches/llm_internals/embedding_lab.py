"""Soft-prompt / virtual-token injection and input-embedding perturbation (M7·1).

Both operations are real activation edits at the reference transformer's
``embedding`` site, executed on an isolated M5·3 session forward pass and always
followed by an explicit clean restored forward pass whose logits are compared
against baseline within the declared dtype tolerance. No weight, KV page or
tokenizer state is mutated and no soft prompt persists after cleanup.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np
import numpy.typing as npt
from pydantic import Field

from pip_core.schemas import StrictModel
from pip_workbenches.llm_internals.inspector import (
    CaptureBudget,
    ForwardSnapshot,
    capture_forward,
)
from pip_workbenches.session.parity import (
    ArrayComparison,
    ParityTolerance,
    compare_arrays,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    FloatArray,
    ReferenceTransformerConfig,
)
from pip_workbenches.session.session import ModelSession

EMBEDDING_LAB_API_VERSION: Final = "m7.1.embedding-lab.v1"


@dataclass(frozen=True)
class SoftPromptInjection:
    """Continuous virtual vectors assigned to existing sequence positions."""

    positions: tuple[int, ...]
    vectors: npt.NDArray[np.floating[Any]]
    mode: Literal["add", "replace"] = "replace"
    label: str = "soft-prompt"

    def __post_init__(self) -> None:
        if not self.positions:
            raise ValueError("soft prompt needs at least one sequence position")
        if tuple(sorted(set(self.positions))) != self.positions:
            raise ValueError("soft prompt positions must be strictly increasing")
        if any(position < 0 for position in self.positions):
            raise ValueError("soft prompt positions must be non-negative")
        if self.mode not in ("add", "replace"):
            raise ValueError("soft prompt mode must be 'add' or 'replace'")
        array = np.asarray(self.vectors, dtype=np.float64)
        if array.ndim != 2 or array.shape[0] != len(self.positions):
            raise ValueError(
                "soft prompt vectors must have shape (len(positions), d_model)"
            )
        if not bool(np.all(np.isfinite(array))):
            raise ValueError("soft prompt vectors must be finite")
        object.__setattr__(self, "vectors", array)


@dataclass(frozen=True)
class EmbeddingPerturbation:
    """One direct input-embedding perturbation at a single token position."""

    position: int
    mode: Literal["add", "scale", "replace"]
    vector: npt.NDArray[np.floating[Any]] | None = None
    factor: float = 1.0
    label: str = ""

    def __post_init__(self) -> None:
        if self.position < 0:
            raise ValueError("perturbation position must be non-negative")
        if self.mode not in ("add", "scale", "replace"):
            raise ValueError("perturbation mode must be add, scale or replace")
        if self.mode in ("add", "replace") and self.vector is None:
            raise ValueError(f"perturbation mode {self.mode!r} requires a vector")
        if self.mode == "scale" and self.vector is not None:
            raise ValueError("scale perturbation does not accept a vector")
        if not math.isfinite(self.factor):
            raise ValueError("perturbation factor must be finite")
        if self.vector is not None:
            array = np.asarray(self.vector, dtype=np.float64)
            if array.ndim not in (1, 3):
                raise ValueError(
                    "perturbation vector must be 1-D (d_model) or (1, 1, d_model)"
                )
            if not bool(np.all(np.isfinite(array))):
                raise ValueError("perturbation vector must be finite")
            object.__setattr__(self, "vector", array)


class EmbeddingInterventionResult(StrictModel):
    """Isolated embedding intervention with explicit restoration parity evidence."""

    api_version: str = EMBEDDING_LAB_API_VERSION
    operation: Literal["soft_prompt_injection", "embedding_perturbation"]
    label: str = Field(min_length=1, max_length=200)
    token_ids: tuple[int, ...] = Field(min_length=1, max_length=1_000_000)
    edits: tuple[dict[str, Any], ...] = Field(min_length=1, max_length=1_024)
    baseline: ForwardSnapshot
    intervened: ForwardSnapshot
    restored: ForwardSnapshot
    baseline_minus_intervened_max_abs_delta: float = Field(ge=0.0)
    changed: bool
    restoration_passed: bool
    restoration_comparison: ArrayComparison
    base_weights_preserved: bool
    base_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    cleanup_performed: Literal[True] = True
    active_soft_prompt_after_reset: Literal[False] = False
    dtype: str
    tolerance: ParityTolerance
    budget: dict[str, Any]
    notes: tuple[str, ...] = (
        "virtual tokens replace or add to embeddings at existing frozen sequence "
        "positions; the reference transformer does not extend token count",
        "every intervention runs isolated per forward call and is followed by a clean "
        "restored forward pass compared within the declared dtype tolerance",
    )

    def descriptor(self) -> dict[str, object]:
        return {
            "api_version": self.api_version,
            "operation": self.operation,
            "label": self.label,
            "token_ids": list(self.token_ids),
            "edits": list(self.edits),
            "baseline": self.baseline.descriptor(),
            "intervened": self.intervened.descriptor(),
            "restored": self.restored.descriptor(),
            "baseline_minus_intervened_max_abs_delta": (
                self.baseline_minus_intervened_max_abs_delta
            ),
            "changed": self.changed,
            "restoration_passed": self.restoration_passed,
            "restoration_comparison": self.restoration_comparison.model_dump(mode="json"),
            "base_weights_preserved": self.base_weights_preserved,
            "base_weights_sha256": self.base_weights_sha256,
            "cleanup_performed": self.cleanup_performed,
            "active_soft_prompt_after_reset": self.active_soft_prompt_after_reset,
            "dtype": self.dtype,
            "tolerance": self.tolerance.model_dump(mode="json"),
            "budget": self.budget,
            "notes": list(self.notes),
        }


def _as_position_vector(
    vector: npt.NDArray[np.floating[Any]],
    *,
    d_model: int,
    dtype: npt.DTypeLike,
) -> FloatArray:
    raw = np.asarray(vector, dtype=np.float64).reshape(-1)
    if raw.shape != (d_model,):
        raise ValueError(
            f"embedding vector has {raw.shape[0]} entries but d_model is {d_model}"
        )
    if not bool(np.all(np.isfinite(raw))):
        raise ValueError("embedding vector must contain finite values")
    return cast(FloatArray, raw.astype(dtype, copy=False).reshape(1, 1, d_model))


class EmbeddingLab:
    """Soft-prompt injection and direct input-embedding perturbation lab."""

    def __init__(
        self,
        session: ModelSession,
        *,
        budget: CaptureBudget | None = None,
        measure_peak: bool = False,
    ) -> None:
        if session.has_live_actuator:  # pragma: no cover - literal False
            raise RuntimeError("embedding lab requires an isolated predict-only session")
        self._session = session
        self._budget = (
            budget if budget is not None else CaptureBudget(dtype=session.identity.dtype)
        )
        self._measure_peak = measure_peak
        self._installed_soft_prompt: SoftPromptInjection | None = None
        self._installed_token_ids: tuple[int, ...] | None = None

    @property
    def session(self) -> ModelSession:
        return self._session

    @property
    def budget(self) -> CaptureBudget:
        return self._budget

    @property
    def config(self) -> ReferenceTransformerConfig:
        return self._session.backend.config

    @property
    def has_installed_soft_prompt(self) -> bool:
        return self._installed_soft_prompt is not None

    def _tolerance(self) -> ParityTolerance:
        return tolerance_for(self._session.identity.dtype)

    def _soft_prompt_edits(
        self,
        token_ids: Sequence[int],
        injection: SoftPromptInjection,
    ) -> tuple[ActivationEdit, ...]:
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        seq_len = len(token_tuple)
        if any(position >= seq_len for position in injection.positions):
            raise ValueError(
                f"soft prompt positions {list(injection.positions)} exceed sequence "
                f"length {seq_len}"
            )
        d_model = self.config.d_model
        dtype = self.config.np_dtype
        edits: list[ActivationEdit] = []
        for index, position in enumerate(injection.positions):
            vector = _as_position_vector(
                np.asarray(injection.vectors[index]), d_model=d_model, dtype=dtype
            )
            if injection.mode == "add":
                edits.append(
                    ActivationEdit.add("embedding", vector, positions=(position,))
                )
            else:
                edits.append(
                    ActivationEdit.replace("embedding", vector, positions=(position,))
                )
        return tuple(edits)

    def _perturbation_edits(
        self,
        token_ids: Sequence[int],
        perturbations: Sequence[EmbeddingPerturbation],
    ) -> tuple[ActivationEdit, ...]:
        token_tuple = tuple(int(token) for token in token_ids)
        if not token_tuple:
            raise ValueError("token_ids must be non-empty")
        seq_len = len(token_tuple)
        d_model = self.config.d_model
        dtype = self.config.np_dtype
        edits: list[ActivationEdit] = []
        for perturbation in perturbations:
            if perturbation.position >= seq_len:
                raise ValueError(
                    f"perturbation position {perturbation.position} exceeds sequence "
                    f"length {seq_len}"
                )
            if perturbation.mode == "scale":
                edits.append(
                    ActivationEdit.scale_by(
                        "embedding",
                        perturbation.factor,
                        positions=(perturbation.position,),
                    )
                )
            else:
                assert perturbation.vector is not None
                vector = _as_position_vector(
                    perturbation.vector, d_model=d_model, dtype=dtype
                )
                if perturbation.mode == "add":
                    edits.append(
                        ActivationEdit.add(
                            "embedding",
                            vector,
                            positions=(perturbation.position,),
                        )
                    )
                else:
                    edits.append(
                        ActivationEdit.replace(
                            "embedding",
                            vector,
                            positions=(perturbation.position,),
                        )
                    )
        return tuple(edits)

    def _run_isolated(
        self,
        token_ids: Sequence[int],
        edits: Sequence[ActivationEdit],
        *,
        operation: Literal["soft_prompt_injection", "embedding_perturbation"],
        label: str,
    ) -> EmbeddingInterventionResult:
        if not edits:
            raise ValueError("embedding intervention requires at least one edit")
        token_tuple = tuple(int(token) for token in token_ids)
        weights_before = self._session.backend.base_weights_sha256
        baseline = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            label=f"{label}:baseline",
            measure_peak=self._measure_peak,
        )
        intervened = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            edits=edits,
            label=f"{label}:intervened",
            measure_peak=self._measure_peak,
        )
        restored = capture_forward(
            self._session,
            self._budget,
            token_tuple,
            label=f"{label}:restored",
            measure_peak=self._measure_peak,
        )
        baseline_logits = np.asarray(
            self._budget.read(baseline.logits_capture), dtype=np.float64
        )
        intervened_logits = np.asarray(
            self._budget.read(intervened.logits_capture), dtype=np.float64
        )
        restored_logits = np.asarray(
            self._budget.read(restored.logits_capture), dtype=np.float64
        )
        tolerance = self._tolerance()
        delta = float(np.max(np.abs(intervened_logits - baseline_logits)))
        restoration = compare_arrays(restored_logits, baseline_logits, tolerance)
        weights_after = self._session.backend.base_weights_sha256
        edit_descriptors = tuple(dict(edit.signature_payload()) for edit in edits)
        return EmbeddingInterventionResult(
            operation=operation,
            label=label,
            token_ids=token_tuple,
            edits=edit_descriptors,
            baseline=baseline,
            intervened=intervened,
            restored=restored,
            baseline_minus_intervened_max_abs_delta=max(0.0, delta),
            changed=delta > tolerance.max_abs_error,
            restoration_passed=restoration.passed,
            restoration_comparison=restoration,
            base_weights_preserved=weights_before == weights_after,
            base_weights_sha256=weights_before,
            dtype=self._session.identity.dtype.value,
            tolerance=tolerance,
            budget=self._budget.snapshot().descriptor(),
        )

    # ------------------------------------------------------------ stateless lab

    def input_embeddings(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int] | None = None,
    ) -> ForwardSnapshot:
        """Capture exact input embeddings at the requested positions."""

        return capture_forward(
            self._session,
            self._budget,
            token_ids,
            taps=("embedding",),
            positions=positions,
            label="input_embeddings",
            measure_peak=self._measure_peak,
        )

    def inject_soft_prompt(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int],
        vectors: npt.ArrayLike,
        mode: Literal["add", "replace"] = "replace",
        label: str = "soft-prompt",
    ) -> EmbeddingInterventionResult:
        """Inject continuous virtual token embeddings with isolated reset."""

        injection = SoftPromptInjection(
            positions=tuple(int(position) for position in positions),
            vectors=np.asarray(vectors, dtype=np.float64),
            mode=mode,
            label=label,
        )
        edits = self._soft_prompt_edits(token_ids, injection)
        return self._run_isolated(
            token_ids,
            edits,
            operation="soft_prompt_injection",
            label=label,
        )

    def perturb_input_embeddings(
        self,
        token_ids: Sequence[int],
        perturbations: Sequence[EmbeddingPerturbation],
        *,
        label: str = "embedding-perturbation",
    ) -> EmbeddingInterventionResult:
        """Apply add/scale/replace input embedding vector perturbations."""

        if not perturbations:
            raise ValueError("at least one embedding perturbation is required")
        edits = self._perturbation_edits(token_ids, perturbations)
        return self._run_isolated(
            token_ids,
            edits,
            operation="embedding_perturbation",
            label=label,
        )

    def add_embedding_vector(
        self,
        token_ids: Sequence[int],
        *,
        position: int,
        vector: npt.ArrayLike,
        label: str = "embedding-add",
    ) -> EmbeddingInterventionResult:
        return self.perturb_input_embeddings(
            token_ids,
            (
                EmbeddingPerturbation(
                    position=position,
                    mode="add",
                    vector=np.asarray(vector, dtype=np.float64),
                    label=label,
                ),
            ),
            label=label,
        )

    def scale_embedding_vector(
        self,
        token_ids: Sequence[int],
        *,
        position: int,
        factor: float,
        label: str = "embedding-scale",
    ) -> EmbeddingInterventionResult:
        return self.perturb_input_embeddings(
            token_ids,
            (
                EmbeddingPerturbation(
                    position=position,
                    mode="scale",
                    factor=factor,
                    label=label,
                ),
            ),
            label=label,
        )

    def replace_embedding_vector(
        self,
        token_ids: Sequence[int],
        *,
        position: int,
        vector: npt.ArrayLike,
        label: str = "embedding-replace",
    ) -> EmbeddingInterventionResult:
        return self.perturb_input_embeddings(
            token_ids,
            (
                EmbeddingPerturbation(
                    position=position,
                    mode="replace",
                    vector=np.asarray(vector, dtype=np.float64),
                    label=label,
                ),
            ),
            label=label,
        )

    # ------------------------------------------------------- stateful injection

    def install_soft_prompt(
        self,
        token_ids: Sequence[int],
        *,
        positions: Sequence[int],
        vectors: npt.ArrayLike,
        mode: Literal["add", "replace"] = "replace",
        label: str = "soft-prompt",
    ) -> tuple[ActivationEdit, ...]:
        """Install one soft prompt for explicit follow-up runs and cleanup."""

        injection = SoftPromptInjection(
            positions=tuple(int(position) for position in positions),
            vectors=np.asarray(vectors, dtype=np.float64),
            mode=mode,
            label=label,
        )
        edits = self._soft_prompt_edits(token_ids, injection)
        self._installed_soft_prompt = injection
        self._installed_token_ids = tuple(int(token) for token in token_ids)
        return edits

    def run_installed(
        self,
        token_ids: Sequence[int],
        *,
        capture_sites: Sequence[str] = (),
        label: str = "installed-soft-prompt",
    ) -> ForwardSnapshot:
        """Run with the installed soft prompt; requires identical frozen tokens."""

        if self._installed_soft_prompt is None:
            raise RuntimeError("no soft prompt is installed")
        token_tuple = tuple(int(token) for token in token_ids)
        if token_tuple != self._installed_token_ids:
            raise ValueError(
                "installed soft prompt is bound to its frozen token sequence; "
                "clear and reinstall for different tokens"
            )
        edits = self._soft_prompt_edits(token_tuple, self._installed_soft_prompt)
        return capture_forward(
            self._session,
            self._budget,
            token_tuple,
            edits=edits,
            taps=tuple(capture_sites),
            label=label,
            measure_peak=self._measure_peak,
        )

    def clear_soft_prompts(self) -> bool:
        """Remove any installed soft prompt; returns True when one was installed."""

        had = self._installed_soft_prompt is not None
        self._installed_soft_prompt = None
        self._installed_token_ids = None
        return had

    def reset_parity(self, token_ids: Sequence[int]) -> ArrayComparison:
        """Verify clean baseline restoration after clearing any installed prompt."""

        self.clear_soft_prompts()
        before = self._run_clean(token_ids)
        after = self._run_clean(token_ids)
        return compare_arrays(
            self._budget.read(after.logits_capture),
            self._budget.read(before.logits_capture),
            self._tolerance(),
        )

    def _run_clean(self, token_ids: Sequence[int]) -> ForwardSnapshot:
        return capture_forward(
            self._session,
            self._budget,
            token_ids,
            label="clean-baseline",
            measure_peak=self._measure_peak,
        )


__all__ = [
    "EMBEDDING_LAB_API_VERSION",
    "EmbeddingInterventionResult",
    "EmbeddingLab",
    "EmbeddingPerturbation",
    "SoftPromptInjection",
]
