"""Immutable baseline, predict-only forks, cache invalidation and blocked replay."""

from __future__ import annotations

import ast
import hashlib
import json

import pytest
from catalog_support import (
    goal_for,
    make_frame_bundle,
    missing_artifact_bundle,
)

from pip_core.catalog import (
    CACHE_KEY_FIELDS,
    FORK_PRESENTATION_KEYS,
    BlockedReplayError,
    ForkBinding,
    PredictOnlyForkEngine,
    frame_bytes_digest,
)
from pip_core.models.backends.reference import ReferenceGroundingBackend
from pip_core.models.capabilities import CapabilityProbeReport
from pip_core.models.prompts import DIRECT_TEMPLATE
from pip_core.schemas.goldens import repo_root

BASELINE_VALUES = {
    "perception.input_resolution": 1024,
    "perception.frame_history": 3,
}


def _engine(report: CapabilityProbeReport) -> PredictOnlyForkEngine:
    return PredictOnlyForkEngine(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, report
    )


def _baseline(engine: PredictOnlyForkEngine, bundle):
    return engine.run_baseline(bundle, goal_for(), BASELINE_VALUES)


def test_baseline_binds_every_component_and_never_mutates_the_bundle(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    digest_before = frame_bytes_digest(three_frame_bundle.frames)
    baseline = _baseline(engine, three_frame_bundle)
    assert baseline.label == "baseline"
    assert baseline.binding.observation_hash == three_frame_bundle.observation_hash
    assert baseline.summary.frame_count == 3
    assert baseline.summary.source_frame_sha256s == tuple(
        frame.sha256 for frame in three_frame_bundle.frames
    )
    for field in CACHE_KEY_FIELDS:
        value = baseline.binding.component_map[field]
        assert value
    for field in (
        "observation_hash",
        "input_hash",
        "config_hash",
        "intervention_hash",
        "cache_key",
    ):
        value = (
            baseline.binding.cache_key
            if field == "cache_key"
            else baseline.binding.component_map[field]
        )
        assert len(value) == 64
        int(value, 16)
    assert frame_bytes_digest(three_frame_bundle.frames) == digest_before
    assert engine.cache_entries == 1


def test_fork_requires_an_explicit_change(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    baseline = _baseline(engine, three_frame_bundle)
    with pytest.raises(ValueError):
        engine.fork(baseline, three_frame_bundle, goal_for(), {})


def test_a_foreign_baseline_is_never_replayed(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    first = _engine(supported_probe)
    second = _engine(supported_probe)
    foreign = first.run_baseline(
        three_frame_bundle, goal_for(), {"perception.input_resolution": 1024}
    )
    own = second.run_baseline(
        three_frame_bundle, goal_for(), {"perception.input_resolution": 768}
    )
    assert foreign.binding != own.binding
    with pytest.raises(ValueError):
        second.fork(
            foreign,
            three_frame_bundle,
            goal_for(),
            {"perception.frame_history": 1},
        )


def test_a_fork_must_replay_the_exact_bundle(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    baseline = _baseline(engine, three_frame_bundle)
    with pytest.raises(ValueError):
        engine.fork(
            baseline,
            make_frame_bundle(1),
            goal_for(),
            {"perception.frame_history": 1},
        )


def test_every_bound_component_changes_the_cache_key(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    baseline = _baseline(engine, three_frame_bundle)
    original = baseline.binding
    for field in CACHE_KEY_FIELDS:
        replacement = (
            hashlib.sha256(field.encode("utf-8")).hexdigest()
            if field.endswith("_hash")
            else f"other-{field}"
        )
        changed = ForkBinding(
            **{**original.component_map, field: replacement}
        )
        assert changed.cache_key != original.cache_key, field
        assert original.changed_components(changed) == (field,)


def test_fork_reports_the_diff_cache_evidence_and_a_null_coordinate_finding(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    baseline = _baseline(engine, three_frame_bundle)
    comparison = engine.fork(
        baseline,
        three_frame_bundle,
        goal_for(),
        {"perception.input_resolution": 512},
    )
    assert comparison.baseline.binding == baseline.binding
    assert comparison.variant.label == "variant"
    assert comparison.variant.binding != baseline.binding
    assert comparison.cache_key_changed is True
    assert comparison.cache_hit is False
    assert comparison.baseline_unchanged is True
    assert "input_hash" in comparison.invalidation_reasons
    assert "config_hash" in comparison.invalidation_reasons
    assert "intervention_hash" in comparison.invalidation_reasons
    assert "observation_hash" not in comparison.invalidation_reasons
    assert comparison.changed_controls == ("perception.input_resolution",)
    # The same frozen frame grounds to the same desktop control; the sub-pixel
    # difference is the real resize rounding, not a fabricated delta.
    assert comparison.coordinate_delta_x == pytest.approx(0.0, abs=1e-6)
    assert comparison.coordinate_delta_y is not None
    assert abs(comparison.coordinate_delta_y) < 2.0
    assert isinstance(comparison.timing_delta_ms, float)
    assert comparison.baseline.summary.model_input_sha256 != (
        comparison.variant.summary.model_input_sha256
    )


def test_repeating_a_fork_hits_the_prediction_cache(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    baseline = _baseline(engine, three_frame_bundle)
    overrides = {"reasoning.max_output_tokens": 128}
    first = engine.fork(baseline, three_frame_bundle, goal_for(), overrides)
    entries_after_first = engine.cache_entries
    second = engine.fork(baseline, three_frame_bundle, goal_for(), overrides)
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert engine.cache_entries == entries_after_first
    assert first.variant.binding.cache_key == second.variant.binding.cache_key


def test_presentation_is_flat_json_safe_and_covers_every_key(
    supported_probe: CapabilityProbeReport,
    three_frame_bundle,
) -> None:
    engine = _engine(supported_probe)
    baseline = _baseline(engine, three_frame_bundle)
    comparison = engine.fork(
        baseline,
        three_frame_bundle,
        goal_for(),
        {"perception.compression_format": "jpeg"},
    )
    presentation = comparison.presentation()
    assert tuple(sorted(presentation)) == tuple(sorted(FORK_PRESENTATION_KEYS))
    assert presentation["blocked_reason"] is None
    assert presentation["cache_key_changed"] is True
    assert presentation["changed_controls"] == ["perception.compression_format"]
    assert presentation["baseline_label"] == "baseline"
    assert presentation["variant_label"] == "variant"
    encoded = json.dumps(presentation)
    assert json.loads(encoded) == presentation


def test_pruned_input_blocks_the_baseline_with_an_inspect_suggestion(
    supported_probe: CapabilityProbeReport,
) -> None:
    engine = _engine(supported_probe)
    bundle = make_frame_bundle(2, pruned_frame_ids=("frame_00",))
    with pytest.raises(BlockedReplayError) as caught:
        _baseline(engine, bundle)
    error = caught.value
    assert error.absent_reason.value == "pruned"
    assert error.frame_ids == ("frame_00",)
    assert "Inspect" in error.suggestion
    assert "cannot be reconstructed" in error.suggestion
    assert error.details["suggestion"] == error.suggestion


def test_missing_artifact_blocks_a_fork_on_the_same_bundle(
    supported_probe: CapabilityProbeReport,
) -> None:
    engine = _engine(supported_probe)
    retained = make_frame_bundle(2)
    baseline = _baseline(engine, retained)
    gone = missing_artifact_bundle()
    assert gone.newest.sha256 == retained.newest.sha256
    with pytest.raises(BlockedReplayError) as caught:
        engine.fork(
            baseline,
            gone,
            goal_for(),
            {"perception.frame_history": 1},
        )
    assert caught.value.absent_reason.value == "missing_artifact"
    assert caught.value.frame_ids == ("frame_00",)


def test_the_catalog_package_holds_no_actuator_or_dispatch_path(
    supported_probe: CapabilityProbeReport,
) -> None:
    catalog_dir = repo_root() / "engine" / "pip_core" / "catalog"
    forbidden_modules = {"subprocess", "ctypes", "Quartz", "AppKit"}
    forbidden_names = {
        "pyautogui",
        "pynput",
        "CGEventCreateMouseEvent",
        "post_event",
    }
    for path in sorted(catalog_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                assert "ipc.dispatch" not in module, path.name
                assert module.split(".")[0] not in forbidden_modules, path.name
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_modules
                    assert alias.name not in forbidden_names
            elif isinstance(node, ast.Name):
                assert node.id not in forbidden_names, path.name
    engine = PredictOnlyForkEngine(
        ReferenceGroundingBackend(), DIRECT_TEMPLATE, supported_probe
    )
    for attribute in ("dispatch", "click", "actuate", "execute_action"):
        assert not hasattr(engine, attribute)
