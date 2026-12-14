"""Reference/no-op parity tolerances, checks and committed-golden helpers (M5·3).

Parity is numeric within a declared dtype tolerance, never an impossible
cross-backend bit-equality claim. This module owns:

* the dtype tolerance table (:data:`PARITY_TOLERANCES`);
* cached incremental vs uncached full forward comparison at named positions
  (logits and named activation taps);
* the no-op intervention suite: no-op activation edit, zero-vector steering,
  zero-weight LoRA adapter, nonzero adapter attach/reset, KV fork/restore and
  weight reset all restore the baseline within declared tolerance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_validator

from pip_core.schemas import StrictModel
from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.reference_backend import (
    ActivationEdit,
    AdapterSpec,
    FloatArray,
    IntArray,
    KVCacheState,
    MLPActivation,
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


class ParityTolerance(StrictModel):
    """Declared absolute/relative tolerance for one numeric dtype."""

    max_abs_error: float = Field(ge=0.0)
    max_rel_error: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _finite_tolerance(self) -> ParityTolerance:
        if not np.isfinite(self.max_abs_error) or not np.isfinite(self.max_rel_error):
            raise ValueError("tolerance values must be finite")
        return self


PARITY_TOLERANCES: Final[dict[ResearchDtype, ParityTolerance]] = {
    ResearchDtype.FLOAT64: ParityTolerance(max_abs_error=1e-9, max_rel_error=1e-8),
    ResearchDtype.FLOAT32: ParityTolerance(max_abs_error=1e-4, max_rel_error=1e-3),
    ResearchDtype.FLOAT16: ParityTolerance(max_abs_error=2e-2, max_rel_error=2e-2),
    ResearchDtype.BFLOAT16: ParityTolerance(max_abs_error=8e-2, max_rel_error=8e-2),
}
"""Declared parity tolerance table per dtype (see ``compare_arrays``)."""


def tolerance_for(dtype: ResearchDtype) -> ParityTolerance:
    """Declared tolerance for ``dtype``."""

    return PARITY_TOLERANCES[dtype]


class ArrayComparison(StrictModel):
    """Result of comparing two numeric arrays under one declared tolerance."""

    passed: bool
    max_abs_error: float = Field(ge=0.0)
    max_rel_error: float = Field(ge=0.0)
    element_count: int = Field(ge=0)


def compare_arrays(
    actual: npt.NDArray[np.generic],
    expected: npt.NDArray[np.generic],
    tolerance: ParityTolerance,
) -> ArrayComparison:
    """Compare arrays with elementwise ``|a-b| <= atol + rtol*|expected|``.

    Both maximum absolute error and maximum relative error (denominator clamped
    at ``1e-12``) are reported for evidence. Shapes must match.
    """

    if actual.shape != expected.shape:
        return ArrayComparison(
            passed=False,
            max_abs_error=float("inf"),
            max_rel_error=float("inf"),
            element_count=0,
        )
    if actual.size == 0:
        return ArrayComparison(passed=True, max_abs_error=0.0, max_rel_error=0.0, element_count=0)
    actual_f = np.asarray(actual, dtype=np.float64)
    expected_f = np.asarray(expected, dtype=np.float64)
    both_equal_inf = np.isinf(actual_f) & np.isinf(expected_f) & (
        np.signbit(actual_f) == np.signbit(expected_f)
    )
    both_nan = np.isnan(actual_f) & np.isnan(expected_f)
    with np.errstate(invalid="ignore"):
        diff = np.abs(actual_f - expected_f)
    diff = np.where(both_equal_inf | both_nan, 0.0, diff)
    bad_nonfinite = (~np.isfinite(diff)) & (~(both_equal_inf | both_nan))
    abs_ok = diff <= tolerance.max_abs_error + tolerance.max_rel_error * np.abs(expected_f)
    passed = bool(np.all((abs_ok | both_equal_inf | both_nan) & ~bad_nonfinite))
    max_abs = float(np.max(diff)) if not bad_nonfinite.any() else float("inf")
    denominator = np.maximum(np.maximum(np.abs(actual_f), np.abs(expected_f)), 1e-12)
    rel = diff / denominator
    max_rel = float(np.max(rel)) if not bad_nonfinite.any() else float("inf")
    return ArrayComparison(
        passed=passed,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        element_count=int(actual.size),
    )


class ParityResult(StrictModel):
    """Cached-vs-uncached parity report for one frozen input."""

    passed: bool
    dtype: ResearchDtype
    tolerance: ParityTolerance
    compared_positions: tuple[int, ...]
    logits_max_abs_error: float = Field(ge=0.0)
    logits_max_rel_error: float = Field(ge=0.0)
    amplification_errors: dict[str, tuple[float, float]] = Field(default_factory=dict)
    worst_site: str
    detail: str = Field(min_length=1, max_length=1_000)


class NoopParityCheck(StrictModel):
    """One restoration/no-op check inside :class:`NoopParityReport`."""

    name: str = Field(min_length=1, max_length=128)
    passed: bool
    max_abs_error: float = Field(ge=0.0)
    max_rel_error: float = Field(ge=0.0)
    tolerance: ParityTolerance
    detail: str = Field(min_length=1, max_length=1_000)


class NoopParityReport(StrictModel):
    """Complete no-op/restoration parity report for one frozen input."""

    passed: bool
    dtype: ResearchDtype
    tolerance: ParityTolerance
    baseline_weights_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checks: tuple[NoopParityCheck, ...] = Field(min_length=1, max_length=64)
    detail: str = Field(min_length=1, max_length=1_000)


def _as_batch_ids(
    backend: ReferenceTransformer,
    token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
) -> IntArray:
    if isinstance(token_ids, np.ndarray):
        ids = np.asarray(token_ids, dtype=np.int64)
    else:
        raw = list(token_ids)
        if raw and isinstance(raw[0], Sequence) and not isinstance(raw[0], (str, bytes)):
            ids = np.asarray(raw, dtype=np.int64)
        else:
            ids = np.asarray([raw], dtype=np.int64)
    if ids.ndim == 1:
        ids = ids.reshape(1, -1)
    if ids.ndim != 2 or ids.shape[1] < 1:
        raise ValueError("token_ids must have shape (seq,) or (batch, seq)")
    _ = backend
    return ids


def _is_pattern_site(site: str) -> bool:
    return site.endswith(".attn_pattern")


def _check_cached_parity_details(
    backend: ReferenceTransformer,
    ids: IntArray,
    prefix_len: int,
    taps: tuple[str, ...],
    requested_positions: tuple[int, ...] | None,
) -> ParityResult:
    total_len = int(ids.shape[1])
    if not 1 <= prefix_len < total_len:
        raise ValueError(
            f"prefix_len must satisfy 1 <= prefix_len < seq_len ({total_len}), got {prefix_len}"
        )
    tolerance = tolerance_for(backend.config.dtype)
    full = backend.forward(ids, taps=taps)
    prefill = backend.forward(
        ids[:, :prefix_len],
        return_cache=True,
        taps=taps,
    )
    assert prefill.kv_cache is not None
    suffix_ids = ids[:, prefix_len:]
    suffix_positions = tuple(range(prefix_len, total_len))
    decode = backend.forward(
        suffix_ids,
        positions=suffix_positions,
        kv_cache=prefill.kv_cache,
        return_cache=False,
        taps=taps,
    )
    all_positions = tuple(range(total_len))
    positions = all_positions if requested_positions is None else requested_positions
    for pos in positions:
        if pos < 0 or pos >= total_len:
            raise ValueError(f"compared position {pos} outside [0, {total_len})")
    index = np.asarray(positions, dtype=np.int64)
    cached_logits = np.concatenate([prefill.raw_logits, decode.raw_logits], axis=1)
    logits_comparison = compare_arrays(
        cached_logits[:, index, :], full.raw_logits[:, index, :], tolerance
    )
    max_abs = logits_comparison.max_abs_error
    max_rel = logits_comparison.max_rel_error
    all_passed = logits_comparison.passed
    worst_site = "logits" if not logits_comparison.passed else "none"
    activation_errors: dict[str, tuple[float, float]] = {}
    for site in taps:
        if _is_pattern_site(site):
            # Pattern shape is (batch, heads, query, key). Compare only query
            # positions computed in this forward pass.
            full_pattern = full.taps[site]
            query_positions = [pos for pos in positions if pos >= prefix_len]
            if not query_positions:
                continue
            q_index = np.asarray([pos - prefix_len for pos in query_positions], dtype=np.int64)
            cached_pattern = decode.taps[site][:, :, q_index, :]
            expected_pattern = full_pattern[:, :, [pos for pos in query_positions], :]
            comparison = compare_arrays(cached_pattern, expected_pattern, tolerance)
        else:
            cached_tap = np.concatenate(
                [prefill.taps[site], decode.taps[site]], axis=1
            )
            expected_tap = full.taps[site][:, index, ...]
            comparison = compare_arrays(cached_tap[:, index, ...], expected_tap, tolerance)
        activation_errors[site] = (comparison.max_abs_error, comparison.max_rel_error)
        max_abs = max(max_abs, comparison.max_abs_error)
        max_rel = max(max_rel, comparison.max_rel_error)
        if not comparison.passed:
            all_passed = False
            worst_site = site
    detail = (
        f"cached prefix={prefix_len} vs uncached full pass over positions {list(positions)} "
        f"in {backend.config.dtype.value}: logits max_abs={logits_comparison.max_abs_error:.3e} "
        f"max_rel={logits_comparison.max_rel_error:.3e}; taps={list(taps)}"
    )
    return ParityResult(
        passed=all_passed,
        dtype=backend.config.dtype,
        tolerance=tolerance,
        compared_positions=positions,
        logits_max_abs_error=logits_comparison.max_abs_error,
        logits_max_rel_error=logits_comparison.max_rel_error,
        amplification_errors=activation_errors,
        worst_site=worst_site,
        detail=detail,
    )


def run_cached_vs_uncached_parity(
    backend: ReferenceTransformer,
    token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
    *,
    prefix_len: int,
    taps: Sequence[str] = (),
    positions: Sequence[int] | None = None,
) -> ParityResult:
    """Compare a cached incremental pass with a full uncached forward pass.

    Prefills ``token_ids[:, :prefix_len]`` into a real :class:`KVCacheState`,
    decodes the remaining suffix from explicit positions, and compares logits and
    every named activation tap at the requested token positions (default: all).
    """

    ids = _as_batch_ids(backend, token_ids)
    tap_tuple = tuple(dict.fromkeys(taps))
    position_tuple = tuple(int(pos) for pos in positions) if positions is not None else None
    return _check_cached_parity_details(
        backend, ids, prefix_len, tap_tuple, position_tuple
    )


def _combine_and_compare(
    backend: ReferenceTransformer,
    baseline_logits: FloatArray,
    candidate_logits: FloatArray,
    *,
    name: str,
    detail: str,
    tolerance: ParityTolerance | None = None,
) -> NoopParityCheck:
    tol = tolerance if tolerance is not None else tolerance_for(backend.config.dtype)
    comparison = compare_arrays(candidate_logits, baseline_logits, tol)
    return NoopParityCheck(
        name=name,
        passed=comparison.passed,
        max_abs_error=comparison.max_abs_error,
        max_rel_error=comparison.max_rel_error,
        tolerance=tol,
        detail=detail
        + f" (max_abs={comparison.max_abs_error:.3e}, max_rel={comparison.max_rel_error:.3e})",
    )


def _default_lora_targets(config: ReferenceTransformerConfig) -> tuple[str, ...]:
    mlp_targets: tuple[str, ...]
    if config.mlp_activation is MLPActivation.GELU:
        mlp_targets = ("mlp.fc1", "mlp.fc2")
    else:
        mlp_targets = ("mlp.gate", "mlp.up", "mlp.down")
    return (
        "attn.w_q",
        "attn.w_k",
        "attn.w_v",
        "attn.w_o",
        *mlp_targets,
    )


def run_noop_intervention_parity(
    backend: ReferenceTransformer,
    token_ids: IntArray | Sequence[int] | Sequence[Sequence[int]],
    *,
    taps: Sequence[str] = ("blocks.0.resid_pre", "blocks.0.attn_out", "ln_final"),
    adapter_spec: AdapterSpec | None = None,
) -> NoopParityReport:
    """Verify every no-op edit, zero adapter, KV fork/restore and reset restores parity."""

    ids = _as_batch_ids(backend, token_ids)
    config = backend.config
    tolerance = tolerance_for(config.dtype)
    tap_tuple = tuple(dict.fromkeys(taps))
    baseline = backend.forward(ids, taps=tap_tuple)
    checks: list[NoopParityCheck] = []

    # 1. No-op activation edit at a named site.
    edit_site = "blocks.0.resid_pre"
    noop_result = backend.forward(
        ids, taps=tap_tuple, edits=(ActivationEdit.noop(edit_site),)
    )
    checks.append(
        _combine_and_compare(
            backend,
            baseline.raw_logits,
            noop_result.raw_logits,
            name="noop_activation_edit",
            detail=f"ActivationEdit.noop at {edit_site}",
        )
    )

    # 2. Zero-vector additive steering is numerical identity.
    zero_vector = np.zeros((1, 1, config.d_model), dtype=config.np_dtype)
    zero_add = backend.forward(
        ids,
        taps=tap_tuple,
        edits=(ActivationEdit.add(edit_site, zero_vector),),
    )
    checks.append(
        _combine_and_compare(
            backend,
            baseline.raw_logits,
            zero_add.raw_logits,
            name="zero_vector_steering",
            detail="additive steering with an exact zero vector restores baseline",
        )
    )

    # 3. Zero-weight LoRA adapter (B=0) is exact identity; detach restores baseline.
    work = backend.clone()
    spec = adapter_spec
    if spec is None:
        spec = AdapterSpec(
            adapter_id="parity-zero-lora",
            rank=2,
            alpha=4.0,
            target_modules=_default_lora_targets(config),
            seed=0,
            b_init_scale=0.0,
            dtype=config.dtype,
        )
    zero_adapter = work.attach_adapter(spec)
    zero_adapter_result = work.forward(ids, taps=tap_tuple)
    checks.append(
        _combine_and_compare(
            backend,
            baseline.raw_logits,
            zero_adapter_result.raw_logits,
            name="zero_weight_lora_adapter",
            detail=f"zero-weight LoRA adapter {zero_adapter.spec.adapter_id!r} (B=0) "
            f"is_zero={zero_adapter.is_zero}",
        )
    )
    work.detach_adapter(spec.adapter_id)
    detached_result = work.forward(ids)
    checks.append(
        _combine_and_compare(
            backend,
            baseline.raw_logits,
            detached_result.raw_logits,
            name="adapter_detach_reset",
            detail=f"detaching {spec.adapter_id!r} restores baseline",
        )
    )

    # 4. Nonzero adapter genuinely changes output, then reset restores baseline.
    nonzero_spec = AdapterSpec(
        adapter_id="parity-nonzero-lora",
        rank=2,
        alpha=4.0,
        target_modules=_default_lora_targets(config),
        seed=7,
        b_init_scale=0.1,
        dtype=config.dtype,
    )
    work.attach_adapter(nonzero_spec)
    nonzero_result = work.forward(ids)
    nonzero_delta = float(
        np.max(np.abs(nonzero_result.raw_logits - baseline.raw_logits))
    )
    work.reset_adapters()
    reset_result = work.forward(ids)
    reset_check = _combine_and_compare(
        backend,
        baseline.raw_logits,
        reset_result.raw_logits,
        name="nonzero_adapter_effect_then_reset",
        detail=(
            f"nonzero adapter changed logits by max_abs={nonzero_delta:.3e}; "
            "reset_adapters restored baseline"
        ),
    )
    checks.append(
        reset_check.model_copy(
            update={"passed": reset_check.passed and nonzero_delta > 0.0}
        )
    )

    # 5. KV fork/edit does not affect baseline cache; fork+restore matches uncached.
    prefix_len = max(1, int(ids.shape[1]) // 2)
    prefill = backend.forward(ids[:, :prefix_len], return_cache=True)
    assert prefill.kv_cache is not None
    baseline_cache: KVCacheState = prefill.kv_cache
    original_digest = baseline_cache.digest()
    forked = baseline_cache.fork()
    edited = forked.with_layer_zeroed(0)
    untouched = baseline_cache.digest() == original_digest
    edited_changed = edited.digest() != original_digest
    if prefix_len < int(ids.shape[1]):
        suffix_positions = tuple(range(prefix_len, int(ids.shape[1])))
        cached_child = backend.forward(
            ids[:, prefix_len:],
            positions=suffix_positions,
            kv_cache=baseline_cache,
        )
        uncached = backend.forward(ids)
        kv_check = _combine_and_compare(
            backend,
            uncached.raw_logits[:, prefix_len:, :],
            cached_child.raw_logits,
            name="kv_fork_restore_parity",
            detail=(
                "fork/edit of KV cache left baseline cache untouched and restored "
                "path matches uncached suffix computation"
            ),
        )
    else:  # pragma: no cover - prefix_len < seq for any >=2 token input
        kv_check = NoopParityCheck(
            name="kv_fork_restore_parity",
            passed=False,
            max_abs_error=float("inf"),
            max_rel_error=float("inf"),
            tolerance=tolerance,
            detail="input must have at least two tokens for KV suffix parity",
        )
    checks.append(
        kv_check.model_copy(
            update={
                "passed": kv_check.passed and untouched and edited_changed,
                "detail": kv_check.detail
                + f" (baseline_digest_untouched={untouched}, edited_changed={edited_changed})",
            }
        )
    )

    # 6. Weight override then reset_baseline restores baseline parity.
    weight_work = backend.clone()
    weight_baseline = weight_work.forward(ids)
    target_param = "blocks.0.attn.w_q"
    overridden = np.array(weight_work.parameters[target_param], copy=True)
    overridden[0, 0] = overridden[0, 0] + 0.05
    weight_work.apply_weight_overrides({target_param: overridden})
    perturbed = weight_work.forward(ids)
    perturbed_delta = float(
        np.max(np.abs(perturbed.raw_logits - weight_baseline.raw_logits))
    )
    weight_work.reset_baseline()
    restored = weight_work.forward(ids)
    weight_check = _combine_and_compare(
        backend,
        weight_baseline.raw_logits,
        restored.raw_logits,
        name="weight_reset_baseline",
        detail=(
            f"weight override changed logits by max_abs={perturbed_delta:.3e}; "
            "reset_baseline restored baseline"
        ),
    )
    checks.append(
        weight_check.model_copy(
            update={"passed": weight_check.passed and perturbed_delta > 0.0}
        )
    )

    # The caller's backend base weights must remain byte-identical.
    base_unchanged = (
        backend.base_weights_sha256 == backend.identity.checkpoint_hash
        and work.base_weights_sha256 == backend.base_weights_sha256
    )
    passed = all(check.passed for check in checks) and base_unchanged
    return NoopParityReport(
        passed=passed,
        dtype=config.dtype,
        tolerance=tolerance,
        baseline_weights_sha256=backend.base_weights_sha256,
        checks=tuple(checks),
        detail=(
            f"all {len(checks)} no-op/restoration checks passed={passed}; "
            f"dtype={config.dtype.value} atol={tolerance.max_abs_error} "
            f"rtol={tolerance.max_rel_error}"
        ),
    )


__all__ = [
    "PARITY_TOLERANCES",
    "ArrayComparison",
    "NoopParityCheck",
    "NoopParityReport",
    "ParityResult",
    "ParityTolerance",
    "compare_arrays",
    "run_cached_vs_uncached_parity",
    "run_noop_intervention_parity",
    "tolerance_for",
]
