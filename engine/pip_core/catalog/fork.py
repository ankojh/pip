"""Immutable baseline + predict-only "Fork & Predict Again" engine.

A fork never mutates the baseline run, never touches a live desktop, and cannot
reach an actuator: the module imports only the pure prediction contracts. Every
fork is bound to the frozen observation, the exact request input, the
model/backend/tokenizer/template/processor revisions, the effective config and the
intervention diff. The prediction cache key is the hash of those components, so a
change in any one of them provably invalidates the cache.

A pruned or missing frame blocks the fork with :class:`BlockedReplayError` and the
honest remedy (switch future steps to Inspect recording). No frame is ever
substituted.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping

from pydantic import Field

from pip_core.catalog.controls import M1_CATALOG
from pip_core.catalog.diff import ConfigDiff, compute_diff
from pip_core.catalog.frames import FrameBundle
from pip_core.catalog.hashing import CACHE_KEY_FIELDS, canonical_hash, prediction_cache_key
from pip_core.catalog.values import format_value
from pip_core.catalog.wiring import CatalogPrediction, CatalogPredictor, frame_bytes_digest
from pip_core.models.capabilities import CapabilityProbeReport
from pip_core.models.contracts import ModelAdapter, ReasoningMode
from pip_core.models.prompts import PromptTemplate
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    ActionType,
    ConfigCatalog,
    Goal,
    JsonScalar,
    Point,
    StrictModel,
)
from pip_core.store.depth import RecordingDepth


class ForkBinding(StrictModel):
    """Every component a frozen fork is bound to."""

    observation_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_rev: str = Field(min_length=1, max_length=128)
    backend_rev: str = Field(min_length=1, max_length=128)
    tokenizer_rev: str = Field(min_length=1, max_length=128)
    chat_template_rev: str = Field(min_length=1, max_length=128)
    processor_rev: str = Field(min_length=1, max_length=128)
    config_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    intervention_hash: str = Field(pattern=r"^[0-9a-f]{64}$")

    @classmethod
    def from_prediction(
        cls, prediction: CatalogPrediction, *, intervention_hash: str
    ) -> ForkBinding:
        """Bind a prediction to its exact identity and intervention."""

        identity = prediction.result.capabilities.identity
        return cls(
            observation_hash=prediction.observation_hash,
            input_hash=prediction.input_hash,
            model_rev=identity.checkpoint_revision,
            backend_rev=identity.backend_revision,
            tokenizer_rev=identity.tokenizer_revision,
            chat_template_rev=identity.chat_template_revision,
            processor_rev=identity.processor_revision,
            config_hash=prediction.config_hash,
            intervention_hash=intervention_hash,
        )

    @property
    def component_map(self) -> dict[str, str]:
        """All bound components keyed by their cache-key name."""

        return {
            "observation_hash": self.observation_hash,
            "input_hash": self.input_hash,
            "model_rev": self.model_rev,
            "backend_rev": self.backend_rev,
            "tokenizer_rev": self.tokenizer_rev,
            "chat_template_rev": self.chat_template_rev,
            "processor_rev": self.processor_rev,
            "config_hash": self.config_hash,
            "intervention_hash": self.intervention_hash,
        }

    @property
    def cache_key(self) -> str:
        """Prediction/KV cache key: any component change yields a new key."""

        return prediction_cache_key(self.component_map)

    def changed_components(self, other: ForkBinding) -> tuple[str, ...]:
        """Names of the components that differ, in cache-key order."""

        mine = self.component_map
        theirs = other.component_map
        return tuple(name for name in CACHE_KEY_FIELDS if mine[name] != theirs[name])


def _optional_float(value: AbsentFloat) -> float | None:
    if isinstance(value, AbsentField):
        return None
    return float(value)


class PredictionSummary(StrictModel):
    """Presentation-sized facts about one prediction (no pixels, no prompts)."""

    proposal_id: str = Field(min_length=1, max_length=64)
    action_type: ActionType
    expected_visible_change: str = Field(min_length=1, max_length=1_000)
    desktop_point: Point | None = None
    image_point: Point | None = None
    total_ms: float = Field(ge=0.0)
    preprocess_ms: float | None = Field(default=None, ge=0.0)
    prefill_ttft_ms: float | None = Field(default=None, ge=0.0)
    decode_ms: float | None = Field(default=None, ge=0.0)
    prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    raw_text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_input_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    image_sha256s: tuple[str, ...] = Field(min_length=1, max_length=8)
    source_frame_sha256s: tuple[str, ...] = Field(min_length=1, max_length=8)
    frame_count: int = Field(ge=1, le=8)
    template_id: str = Field(min_length=1, max_length=64)
    reasoning_mode: ReasoningMode


def summarise_prediction(
    prediction: CatalogPrediction, *, source_frame_sha256s: tuple[str, ...]
) -> PredictionSummary:
    """Convert a full prediction into its stable presentation facts."""

    result = prediction.result
    proposal = result.proposal
    coordinates = proposal.target.coordinates if proposal.target is not None else None
    timings = result.timings
    return PredictionSummary(
        proposal_id=proposal.proposal_id,
        action_type=proposal.action_type,
        expected_visible_change=proposal.expected_visible_change,
        desktop_point=coordinates.point if coordinates is not None else None,
        image_point=result.parsed_action.point_model_px,
        total_ms=timings.total_ms,
        preprocess_ms=_optional_float(timings.preprocess_ms),
        prefill_ttft_ms=_optional_float(timings.prefill_ttft_ms),
        decode_ms=_optional_float(timings.decode_ms),
        prompt_sha256=hashlib.sha256(
            result.prompt.prompt_text.encode("utf-8")
        ).hexdigest(),
        raw_text_sha256=hashlib.sha256(
            result.raw_texts[-1].encode("utf-8")
        ).hexdigest(),
        model_input_sha256=result.evidence.model_input_sha256,
        image_sha256s=prediction.image_sha256s,
        source_frame_sha256s=source_frame_sha256s,
        frame_count=prediction.frame_count,
        template_id=result.template_id,
        reasoning_mode=result.reasoning_mode,
    )


class ForkRun(StrictModel):
    """One labelled run (baseline or variant) with its binding and values."""

    label: str = Field(min_length=1, max_length=64)
    binding: ForkBinding
    summary: PredictionSummary
    values: dict[str, JsonScalar] = Field(default_factory=dict)
    config_diff: ConfigDiff | None = None


FORK_PRESENTATION_KEYS: tuple[str, ...] = (
    "baseline_label",
    "baseline_action",
    "baseline_x",
    "baseline_y",
    "baseline_total_ms",
    "baseline_proposal",
    "variant_label",
    "variant_action",
    "variant_x",
    "variant_y",
    "variant_total_ms",
    "variant_proposal",
    "delta_x",
    "delta_y",
    "timing_delta_ms",
    "observation_hash",
    "config_hash",
    "intervention_hash",
    "cache_key",
    "cache_key_changed",
    "cache_hit",
    "baseline_unchanged",
    "changed_controls",
    "invalidation_reasons",
    "blocked_reason",
    "blocked_detail",
    "inspect_suggestion",
)
"""Exactly the flat keys the Swift fork preview decodes."""


class ForkComparisonResult(StrictModel):
    """Side-by-side baseline vs. variant with deltas and cache evidence."""

    baseline: ForkRun
    variant: ForkRun
    coordinate_delta_x: float | None = None
    coordinate_delta_y: float | None = None
    timing_delta_ms: float
    cache_key_changed: bool
    cache_hit: bool
    invalidation_reasons: tuple[str, ...] = ()
    baseline_unchanged: bool

    @property
    def changed_controls(self) -> tuple[str, ...]:
        """Control ids the intervention changed."""

        if self.variant.config_diff is None:
            return ()
        return self.variant.config_diff.modified_ids

    def presentation(self) -> dict[str, object]:
        """Flat, JSON-safe view for the Swift ``ForkPreviewView``."""

        baseline_point = self.baseline.summary.desktop_point
        variant_point = self.variant.summary.desktop_point
        return {
            "baseline_label": self.baseline.label,
            "baseline_action": self.baseline.summary.action_type.value,
            "baseline_x": baseline_point.x if baseline_point is not None else None,
            "baseline_y": baseline_point.y if baseline_point is not None else None,
            "baseline_total_ms": self.baseline.summary.total_ms,
            "baseline_proposal": self.baseline.summary.proposal_id,
            "variant_label": self.variant.label,
            "variant_action": self.variant.summary.action_type.value,
            "variant_x": variant_point.x if variant_point is not None else None,
            "variant_y": variant_point.y if variant_point is not None else None,
            "variant_total_ms": self.variant.summary.total_ms,
            "variant_proposal": self.variant.summary.proposal_id,
            "delta_x": self.coordinate_delta_x,
            "delta_y": self.coordinate_delta_y,
            "timing_delta_ms": self.timing_delta_ms,
            "observation_hash": self.baseline.binding.observation_hash,
            "config_hash": self.variant.binding.config_hash,
            "intervention_hash": self.variant.binding.intervention_hash,
            "cache_key": self.variant.binding.cache_key,
            "cache_key_changed": self.cache_key_changed,
            "cache_hit": self.cache_hit,
            "baseline_unchanged": self.baseline_unchanged,
            "changed_controls": list(self.changed_controls),
            "invalidation_reasons": list(self.invalidation_reasons),
            "blocked_reason": None,
            "blocked_detail": None,
            "inspect_suggestion": None,
        }


class PredictOnlyForkEngine:
    """Run a frozen baseline once, then fork it with explicit overrides."""

    def __init__(
        self,
        adapter: ModelAdapter,
        template: PromptTemplate,
        report: CapabilityProbeReport,
        *,
        catalog: ConfigCatalog = M1_CATALOG,
        recording_depth: RecordingDepth = RecordingDepth.MINIMAL,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._adapter = adapter
        self._template = template
        self._report = report
        self._catalog = catalog
        self._recording_depth = recording_depth
        self._clock = clock
        self._cache: dict[str, ForkRun] = {}
        self._baseline: ForkRun | None = None
        self._baseline_frame_digest: str | None = None

    @property
    def cache_entries(self) -> int:
        """How many prediction results are cached."""

        return len(self._cache)

    @property
    def baseline(self) -> ForkRun | None:
        """The baseline run captured by this engine, if any."""

        return self._baseline

    def _predict(
        self,
        bundle: FrameBundle,
        goal: Goal,
        *,
        values: Mapping[str, JsonScalar],
        profile_values: Mapping[str, JsonScalar] | None,
        profile_id: str | None,
    ) -> CatalogPrediction:
        predictor = CatalogPredictor(
            self._adapter,
            self._template,
            self._report,
            values,
            profile_values=profile_values,
            profile_id=profile_id,
            recording_depth=self._recording_depth,
            clock=self._clock,
        )
        return predictor.predict(bundle, goal)

    def run_baseline(
        self,
        bundle: FrameBundle,
        goal: Goal,
        values: Mapping[str, JsonScalar] | None = None,
        *,
        profile_values: Mapping[str, JsonScalar] | None = None,
        profile_id: str | None = None,
    ) -> ForkRun:
        """Capture the immutable baseline. The baseline is never rewritten."""

        frames = bundle.require_replayable()
        prediction = self._predict(
            bundle,
            goal,
            values=values or {},
            profile_values=profile_values,
            profile_id=profile_id,
        )
        binding = ForkBinding.from_prediction(
            prediction, intervention_hash=canonical_hash({"kind": "baseline"})
        )
        run = ForkRun(
            label="baseline",
            binding=binding,
            summary=summarise_prediction(
                prediction,
                source_frame_sha256s=tuple(frame.sha256 for frame in frames),
            ),
            values=prediction.values,
        )
        self._cache[binding.cache_key] = run
        self._baseline = run
        self._baseline_frame_digest = frame_bytes_digest(frames)
        return run

    def fork(
        self,
        baseline: ForkRun,
        bundle: FrameBundle,
        goal: Goal,
        overrides: Mapping[str, JsonScalar],
        *,
        label: str = "variant",
    ) -> ForkComparisonResult:
        """Replay the exact frozen bundle with an explicit knob diff.

        ``overrides`` must be non-empty: a fork without a change is not a fork.
        The baseline's values become the variant's profile baseline, so a
        disabled override falls back to the value the baseline actually used.
        """

        if not overrides:
            raise ValueError("a fork requires at least one explicit change")
        if self._baseline is None or baseline.binding != self._baseline.binding:
            raise ValueError(
                "fork requires the baseline captured by this engine; "
                "a foreign baseline is never replayed"
            )
        frames = bundle.require_replayable()
        frame_hashes = tuple(frame.sha256 for frame in frames)
        if frame_hashes != baseline.summary.source_frame_sha256s:
            raise ValueError(
                "a fork must replay the exact frozen bundle the baseline used"
            )
        prediction = self._predict(
            bundle,
            goal,
            values=overrides,
            profile_values=baseline.values,
            profile_id=baseline.label,
        )
        intervention_hash = canonical_hash(
            {
                "kind": "intervention",
                "overrides": {
                    key: overrides[key] for key in sorted(overrides)
                },
            }
        )
        binding = ForkBinding.from_prediction(
            prediction, intervention_hash=intervention_hash
        )
        diff = compute_diff(
            self._catalog,
            baseline.values,
            prediction.values,
            baseline_profile_id=baseline.label,
        )
        cached = self._cache.get(binding.cache_key)
        cache_hit = cached is not None
        run = cached or ForkRun(
            label=label,
            binding=binding,
            summary=summarise_prediction(
                prediction, source_frame_sha256s=frame_hashes
            ),
            values=prediction.values,
            config_diff=diff,
        )
        if cached is None:
            self._cache[binding.cache_key] = run

        baseline_point = baseline.summary.desktop_point
        variant_point = run.summary.desktop_point
        delta_x = (
            variant_point.x - baseline_point.x
            if variant_point is not None and baseline_point is not None
            else None
        )
        delta_y = (
            variant_point.y - baseline_point.y
            if variant_point is not None and baseline_point is not None
            else None
        )
        baseline_unchanged = (
            frame_bytes_digest(frames) == self._baseline_frame_digest
            and baseline.binding == self._baseline.binding
        )
        return ForkComparisonResult(
            baseline=baseline,
            variant=run,
            coordinate_delta_x=delta_x,
            coordinate_delta_y=delta_y,
            timing_delta_ms=run.summary.total_ms - baseline.summary.total_ms,
            cache_key_changed=run.binding.cache_key != baseline.binding.cache_key,
            cache_hit=cache_hit,
            invalidation_reasons=baseline.binding.changed_components(run.binding),
            baseline_unchanged=baseline_unchanged,
        )


__all__ = [
    "FORK_PRESENTATION_KEYS",
    "ForkBinding",
    "ForkComparisonResult",
    "ForkRun",
    "PredictOnlyForkEngine",
    "PredictionSummary",
    "format_value",
    "summarise_prediction",
]
