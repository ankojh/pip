"""Parity tolerance table, cached/uncached parity, no-op suite and golden fixture."""

from __future__ import annotations

import json

import numpy as np
import pytest
from golden_support import (
    FLOAT_DERIVED_HASH_FIELDS,
    FLOAT_VALUE_FIELDS,
    GOLDEN_INPUT_TOKEN_IDS,
    GOLDEN_POSITIONS,
    GOLDEN_TAPS,
    build_golden_payload,
    golden_path,
    golden_payload_sha256,
    on_golden_reference_platform,
)

from pip_workbenches.session.identity import ResearchDtype
from pip_workbenches.session.parity import (
    PARITY_TOLERANCES,
    ArrayComparison,
    compare_arrays,
    run_cached_vs_uncached_parity,
    run_noop_intervention_parity,
    tolerance_for,
)
from pip_workbenches.session.reference_backend import (
    AdapterSpec,
    ReferenceTransformer,
    ReferenceTransformerConfig,
)


def test_parity_tolerance_table_is_declared_for_every_dtype() -> None:
    assert set(PARITY_TOLERANCES) == set(ResearchDtype)
    for dtype in ResearchDtype:
        tolerance = tolerance_for(dtype)
        assert tolerance.max_abs_error >= 0.0
        assert tolerance.max_rel_error >= 0.0
    assert tolerance_for(ResearchDtype.FLOAT64).max_abs_error < tolerance_for(
        ResearchDtype.FLOAT32
    ).max_abs_error
    assert tolerance_for(ResearchDtype.FLOAT32).max_abs_error < tolerance_for(
        ResearchDtype.FLOAT16
    ).max_abs_error
    assert tolerance_for(ResearchDtype.FLOAT16).max_abs_error < tolerance_for(
        ResearchDtype.BFLOAT16
    ).max_abs_error


def test_compare_arrays_reports_absolute_and_relative_errors() -> None:
    tolerance = tolerance_for(ResearchDtype.FLOAT64)
    exact = compare_arrays(np.array([1.0, 2.0]), np.array([1.0, 2.0]), tolerance)
    assert isinstance(exact, ArrayComparison)
    assert exact.passed and exact.max_abs_error == 0.0 and exact.max_rel_error == 0.0
    close = compare_arrays(np.array([1.0 + 1e-12]), np.array([1.0]), tolerance)
    assert close.passed
    assert close.max_abs_error == pytest.approx(1e-12)
    far = compare_arrays(np.array([1.0]), np.array([2.0]), tolerance)
    assert not far.passed
    assert far.max_abs_error == pytest.approx(1.0)
    assert far.max_rel_error == pytest.approx(0.5)
    mismatch = compare_arrays(np.array([1.0]), np.array([1.0, 2.0]), tolerance)
    assert not mismatch.passed
    empty = compare_arrays(np.array([]), np.array([]), tolerance)
    assert empty.passed and empty.element_count == 0
    inf_equal = compare_arrays(
        np.array([1.0, -np.inf]), np.array([1.0, -np.inf]), tolerance
    )
    assert inf_equal.passed


@pytest.mark.parametrize("dtype", [ResearchDtype.FLOAT64, ResearchDtype.FLOAT32])
def test_cached_vs_uncached_parity_at_named_positions_and_taps(
    dtype: ResearchDtype,
) -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig(dtype=dtype))
    ids = (2, 5, 8, 11, 14, 17)
    taps = (
        "embedding",
        "blocks.0.resid_pre",
        "blocks.0.attn_pattern",
        "blocks.0.mlp_out",
        "ln_final",
    )
    result = run_cached_vs_uncached_parity(
        backend,
        ids,
        prefix_len=3,
        taps=taps,
        positions=(1, 2, 3, 4, 5),
    )
    assert result.passed
    assert result.dtype is dtype
    assert result.compared_positions == (1, 2, 3, 4, 5)
    assert result.worst_site == "none"
    assert result.logits_max_abs_error <= result.tolerance.max_abs_error
    assert set(result.amplification_errors) == set(taps)
    for site, (max_abs, max_rel) in result.amplification_errors.items():
        assert max_abs >= 0.0 and max_rel >= 0.0
        assert max_abs <= result.tolerance.max_abs_error, site
    # Pattern-only comparison when the requested positions are suffix-only.
    pattern_result = run_cached_vs_uncached_parity(
        backend,
        ids,
        prefix_len=4,
        taps=("blocks.0.attn_pattern",),
        positions=(4, 5),
    )
    assert pattern_result.passed
    assert pattern_result.amplification_errors["blocks.0.attn_pattern"][0] <= 1e-9


def test_cached_parity_rejects_invalid_prefix_len_and_positions() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    with pytest.raises(ValueError):
        run_cached_vs_uncached_parity(backend, (1, 2, 3), prefix_len=0)
    with pytest.raises(ValueError):
        run_cached_vs_uncached_parity(backend, (1, 2, 3), prefix_len=3)
    with pytest.raises(ValueError):
        run_cached_vs_uncached_parity(backend, (1, 2, 3), prefix_len=1, positions=(9,))


def test_noop_intervention_parity_restores_edit_adapter_kv_and_weights() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    ids = (1, 2, 3, 4, 5, 6)
    report = run_noop_intervention_parity(backend, ids)
    assert report.passed
    assert report.baseline_weights_sha256 == backend.base_weights_sha256
    names = {check.name for check in report.checks}
    assert names == {
        "noop_activation_edit",
        "zero_vector_steering",
        "zero_weight_lora_adapter",
        "adapter_detach_reset",
        "nonzero_adapter_effect_then_reset",
        "kv_fork_restore_parity",
        "weight_reset_baseline",
    }
    for check in report.checks:
        assert check.passed, check.name
        assert check.max_abs_error <= check.tolerance.max_abs_error
        assert check.detail
    assert backend.base_weights_sha256 == report.baseline_weights_sha256
    assert backend.active_adapter_ids == ()


def test_noop_parity_accepts_custom_adapter_spec() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig(tie_embeddings=True))
    spec = AdapterSpec(
        adapter_id="custom-zero",
        rank=1,
        alpha=2.0,
        target_modules=("attn.w_q", "mlp.fc2"),
        seed=9,
        b_init_scale=0.0,
    )
    report = run_noop_intervention_parity(backend, (3, 4, 5), adapter_spec=spec)
    assert report.passed


def test_committed_reference_golden_is_reproducible_and_exact() -> None:
    path = golden_path()
    assert path.is_file()
    golden = json.loads(path.read_text(encoding="utf-8"))
    payload = build_golden_payload()

    # Config, seed, checkpoint hash, tokenizer, chat template and tap shapes are
    # bit-exact on every host: weight generation is seeded RNG, not BLAS.
    assert set(payload) == set(golden)
    architecture_scoped = set(FLOAT_VALUE_FIELDS) | set(FLOAT_DERIVED_HASH_FIELDS)
    for key in sorted(set(payload) - architecture_scoped):
        assert payload[key] == golden[key], key

    # The forward pass runs through the host BLAS, so the logits are only equal
    # within the declared float64 parity tolerance away from the golden's platform.
    logits_comparison = compare_arrays(
        np.asarray(payload["logits_at_positions"], dtype=np.float64),
        np.asarray(golden["logits_at_positions"], dtype=np.float64),
        tolerance_for(ResearchDtype.FLOAT64),
    )
    assert logits_comparison.passed, logits_comparison

    if on_golden_reference_platform():
        # On the platform the golden was generated on, nothing may drift at all.
        assert payload == golden
        assert golden_payload_sha256(payload) == golden_payload_sha256(golden)

    assert golden["schema_version"] == "m5.3.reference-parity-golden.v1"
    assert golden["input_token_ids"] == list(GOLDEN_INPUT_TOKEN_IDS)
    assert golden["positions"] == list(GOLDEN_POSITIONS)
    assert golden["tap_shapes"]["blocks.0.attn_pattern"][-2:] == [8, 8]
    assert set(golden["tap_sha256"]) == set(GOLDEN_TAPS)

    # Two independent constructions with the fixed seed agree bit-for-bit.
    first = ReferenceTransformer(ReferenceTransformerConfig())
    second = ReferenceTransformer(ReferenceTransformerConfig())
    forward_first = first.forward(GOLDEN_INPUT_TOKEN_IDS, taps=GOLDEN_TAPS)
    forward_second = second.forward(GOLDEN_INPUT_TOKEN_IDS, taps=GOLDEN_TAPS)
    assert first.base_weights_sha256 == golden["checkpoint_hash"]
    assert np.array_equal(forward_first.raw_logits, forward_second.raw_logits)
    for site in GOLDEN_TAPS:
        assert np.array_equal(forward_first.taps[site], forward_second.taps[site])
    logits_at_positions = forward_first.raw_logits[0, list(GOLDEN_POSITIONS), :]
    expected_logits = np.asarray(golden["logits_at_positions"], dtype=np.float64).reshape(
        logits_at_positions.shape
    )
    if on_golden_reference_platform():
        assert np.array_equal(logits_at_positions, expected_logits)
    else:
        rebuilt = compare_arrays(
            logits_at_positions,
            expected_logits,
            tolerance_for(ResearchDtype.FLOAT64),
        )
        assert rebuilt.passed, rebuilt
