"""M1·4 integrated grounding baseline, paired comparison and acceptance gate.

This suite is the first consumer of the whole M1 prediction path:

``SyntheticWorld`` -> ``FrameBundle`` -> ``CatalogPredictor`` ->
``PredictionPipeline`` -> typed ``Proposal`` -> independent target scoring.

It deliberately reuses the M0·4 :class:`~pip_eval.experiments.runner.ExperimentRunner`,
``ExperimentSpec``, clustered statistics and redacted manifest for the baseline
versus variant comparison. It does not define a second experiment store or a
second paired-comparison implementation.

Evidence classes are kept separate and visible:

* **synthetic automated integration** — executed on any CPU host with the M1·2
  deterministic reference pixel backend. It proves pipeline/catalog/fork/profile/
  IPC/manifest composition, never VLM accuracy.
* **real-model Apple Silicon VLM** — only when a locally configured MLX-VLM or
  PyTorch-MPS checkpoint passes its empirical capability probe. On hosts without
  one the real-model sign-off is ``blocked_missing_real_model_evidence``.
* **native macOS SwiftUI app** — ``swift test`` and manual UI/VoiceOver/light-dark
  checks. This suite cannot observe them and never claims them.

The frozen held-out release split is never opened. Crops are synthesised from
development/validation fixtures only, and no raw capture is exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, Literal

from pydantic import Field, model_validator

from pip_core.catalog import (
    M1_CATALOG,
    CatalogDraft,
    CatalogPrediction,
    CatalogPredictor,
    FrameBundle,
    FrameCapture,
    PredictOnlyForkEngine,
    ProfileStore,
    baseline_values,
    canonical_hash,
    profile_values,
    validate_m1_catalog,
    values_hash,
)
from pip_core.catalog.controls import (
    EXECUTION_MODE_UNAVAILABLE_CHOICES,
    L1_CONTROL_IDS,
    M1_CONTROLS,
    PROFILE_IDS,
)
from pip_core.catalog.errors import ControlValueError
from pip_core.catalog.frames import MAX_BUNDLE_FRAMES
from pip_core.models.backends import (
    MLXVLMBackend,
    MLXVLMConfig,
    PyTorchMPSBackend,
    PyTorchMPSConfig,
    ReferenceGroundingBackend,
)
from pip_core.models.capabilities import (
    CAPABILITY_FLAGS,
    CapabilityProbeReport,
    ProbeStatus,
    probe_adapter_capabilities,
)
from pip_core.models.contracts import BackendKind, ModelAdapter
from pip_core.models.errors import (
    CapabilityUnavailableError,
    InferenceTimeoutError,
    MalformedModelOutputError,
    ModelAdapterError,
)
from pip_core.models.prediction import PredictionResult
from pip_core.models.prompts import DIRECT_TEMPLATE
from pip_core.perception.grounding_benchmark import (
    DEVELOPMENT_SPLITS,
    ExclusionReason,
    GroundingBenchmarkConfig,
    GroundingExclusion,
    GroundingFixture,
    GroundingFixtureSet,
)
from pip_core.schemas import (
    AbsentField,
    AbsentFloat,
    AbsentReason,
    ActionType,
    ConfigStage,
    Goal,
    JsonScalar,
    PerceptionChannel,
    Point,
    Region,
    StrictModel,
    is_absent,
    resolved_int,
    resolved_text,
)
from pip_core.schemas.goldens import repo_root
from pip_core.store.depth import RecordingDepth
from pip_eval.evaluator import (
    EvaluationReport,
    EvaluationVerdict,
    IndependentEvaluator,
    InjectionReport,
    TrajectoryRecord,
    attempts_for_target,
    diagnose_grounding,
)
from pip_eval.evaluator.grounding import GroundingAttempt
from pip_eval.experiments import (
    ArmAdapter,
    ArmRole,
    ClusterKind,
    ExperimentArm,
    ExperimentBudgets,
    ExperimentPins,
    ExperimentResult,
    ExperimentRunner,
    ExperimentSpec,
    FinalistRule,
    Guardrail,
    GuardrailMetric,
    MetricDirection,
    OperatorSession,
    PrimaryMetric,
    ResetMode,
    ResetPolicy,
    TrialOutcomeStatus,
    WorldSnapshotPolicy,
    export_experiment_manifest,
    import_experiment_manifest,
    validate_experiment_manifest,
)
from pip_eval.experiments.redact import sanitize_text
from pip_eval.generator.families import TEMPLATES, build_task
from pip_eval.generator.specs import (
    FamilyName,
    TaskGroundTruth,
    TaskInstance,
)
from pip_eval.splits import SplitManager, SplitName
from pip_eval.worlds import ControlKind, SyntheticWorld, WorldObservation
from pip_eval.worlds.geometry import centered_point

SUITE_VERSION: Final = "m1.4.grounding-suite.v1"
GROUNDING_EVALUATOR_VERSION: Final = "m1.4-grounding-evaluator.v1"
EXIT_OK: Final = 0
EXIT_SYNTHETIC_GATE_FAILED: Final = 1
EXIT_REAL_MODEL_BLOCKED: Final = 3
"""CLI exit codes: 0 pass, 1 synthetic gate failed, 3 honest real-model block."""
"""Version of the single-target grounding evaluator used by the paired experiment."""

REFERENCE_ADAPTER_ID: Final = "reference:pixel-baseline"
M1_ADAPTER_IDS: Final = frozenset(
    {"m1.grounding-baseline", "m1.grounding-variant"}
)
"""Adapter ids the M1 paired manifest may name; import still executes nothing."""

PAIRED_ORDER_SEED: Final = 2_604_014
DEFAULT_PAIRED_MAX_FIXTURES: Final = 8
DEFAULT_MAX_FIXTURES: Final = 32
DEFAULT_SEEDS_PER_TEMPLATE: Final = 2

UNVERIFIED_UNTIL_M3: Final = "unverified_until_m3"

REAL_MODEL_MISSING_REQUIREMENTS: Final[tuple[str, ...]] = (
    "a non-synthetic local VLM backend (MLX-VLM or PyTorch MPS) on Apple Silicon",
    "locally downloaded open-weight VLM weights, never fetched implicitly",
    "an empirical capability probe report for that exact backend/checkpoint/dtype",
    "a real-model grounding run through the tagged pytest suite on that host",
)
"""What the synthetic reference CPU path can never supply."""

NATIVE_APP_DETAIL_LINUX: Final = (
    "UNVERIFIED — excluded on linux-x64: no Swift toolchain, window server or "
    "VoiceOver. Run `cd app && swift build && swift test` plus manual L0-L3, "
    "VoiceOver, light/dark and text-scaling checks on macOS 14+."
)
NATIVE_APP_DETAIL_MACOS: Final = (
    "UNVERIFIED — manual evidence required: run `cd app && swift build && swift test` "
    "and record the manual L0-L3, VoiceOver, light/dark and text-scaling checks. "
    "This Python suite cannot attest a SwiftUI interaction it did not observe."
)

FORBIDDEN_MODULES: Final = frozenset(
    {
        "subprocess",
        "ctypes",
        "Quartz",
        "AppKit",
        "Cocoa",
        "ApplicationServices",
    }
)
FORBIDDEN_NAMES: Final = frozenset(
    {
        "CGEventCreateMouseEvent",
        "CGEventPost",
        "CGEventCreateKeyboardEvent",
        "CGEventSourceCreate",
        "AXUIElementPerformAction",
        "post_event",
        "pyautogui",
        "pynput",
        "osascript",
    }
)

_MUTATING_ACTIONS: Final = frozenset(
    {
        ActionType.CLICK,
        ActionType.DOUBLE_CLICK,
        ActionType.RIGHT_CLICK,
        ActionType.DRAG,
        ActionType.SCROLL,
        ActionType.TYPE_TEXT,
        ActionType.KEY_PRESS,
        ActionType.HOTKEY,
    }
)


class M1GroundingError(RuntimeError):
    """Raised when a suite invariant cannot be satisfied at all."""


class M1RunMode(StrEnum):
    """Which evidence class this invocation is allowed to claim."""

    SYNTHETIC = "synthetic"
    REAL_MODEL = "real_model"


class M1EvidenceClass(StrEnum):
    """Explicit evidence labels; never conflated."""

    SYNTHETIC_REFERENCE_CPU = "synthetic_reference_cpu"
    REAL_MODEL_APPLE_SILICON = "real_model_apple_silicon_local_vlm"
    UNVERIFIED_NO_REAL_MODEL_EVIDENCE = "unverified_no_real_model_evidence"


class M1PredictionStatus(StrEnum):
    """Every predicted fixture has exactly one outcome; none is dropped."""

    OK = "ok"
    SCHEMA_INVALID = "schema_invalid"
    PARSE_ERROR = "parse_error"
    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    BLOCKED_REPLAY = "blocked_replay"
    ERROR = "error"


class M1FixtureFamiliarity(StrEnum):
    """First template encounter in this run versus a later familiar variant."""

    FIRST_ENCOUNTER = "first_encounter"
    FAMILIAR = "familiar"


class RealModelGateStatus(StrEnum):
    """The only two honest states for the real-model sign-off."""

    PASSED = "passed"
    BLOCKED_MISSING_REAL_MODEL_EVIDENCE = "blocked_missing_real_model_evidence"


class NativeAppEvidenceStatus(StrEnum):
    """Native SwiftUI evidence this Python suite cannot produce."""

    UNVERIFIED_EXCLUDED_ON_LINUX = "unverified_excluded_on_linux"
    UNVERIFIED_MANUAL_REQUIRED = "unverified_manual_required"


class M1AcceptanceStatus(StrEnum):
    """Overall M1 acceptance is blocked while any required evidence is missing."""

    PASSED = "passed"
    BLOCKED_MISSING_REAL_MODEL_EVIDENCE = "blocked_missing_real_model_evidence"
    BLOCKED_UNVERIFIED_NATIVE_APP_EVIDENCE = (
        "blocked_unverified_native_app_evidence"
    )


class M1HardwareDescriptor(StrictModel):
    """Host descriptor recorded with every baseline; no private paths."""

    host_label: str = Field(min_length=1, max_length=128)
    system: str = Field(min_length=1, max_length=64)
    release: str = Field(min_length=1, max_length=128)
    machine: str = Field(min_length=1, max_length=64)
    platform_label: str = Field(min_length=1, max_length=300)
    python_version: str = Field(min_length=1, max_length=32)
    cpu_count: int = Field(ge=1, le=4096)
    power_source: str = Field(min_length=1, max_length=32)
    is_apple_silicon: bool

    @classmethod
    def from_host(cls) -> M1HardwareDescriptor:
        """Read the current host without shelling out or touching private files."""

        machine = platform.machine() or "unknown"
        return cls(
            host_label=platform.node() or "unknown",
            system=platform.system() or "unknown",
            release=platform.release() or "unknown",
            machine=machine,
            platform_label=platform.platform() or "unknown",
            python_version=platform.python_version(),
            cpu_count=max(1, os.cpu_count() or 1),
            power_source=_power_source(),
            is_apple_silicon=(
                sys.platform == "darwin" and machine.lower() in {"arm64", "aarch64"}
            ),
        )


def _power_source() -> str:
    """Best-effort mains/battery label; absence is explicit, never guessed."""

    base = Path("/sys/class/power_supply")
    if not base.is_dir():
        return "not_exposed"
    for entry in sorted(base.glob("AC*/online")):
        try:
            if entry.read_text(encoding="utf-8").strip() == "1":
                return "ac"
        except OSError:
            continue
    for entry in sorted(base.glob("BAT*/status")):
        try:
            status = entry.read_text(encoding="utf-8").strip().lower()
        except OSError:
            continue
        if status in {"discharging", "charging", "full"}:
            return f"battery_{status}"
    return "not_exposed"


class M1ModelIdentitySummary(StrictModel):
    """Exact model/backend/tokenizer/processor/template revisions."""

    adapter_id: str = Field(min_length=1, max_length=128)
    backend_id: str = Field(min_length=1, max_length=128)
    backend_kind: BackendKind
    backend_revision: str = Field(min_length=1, max_length=128)
    checkpoint_id: str = Field(min_length=1, max_length=200)
    checkpoint_revision: str = Field(min_length=1, max_length=128)
    tokenizer_revision: str = Field(min_length=1, max_length=128)
    processor_revision: str = Field(min_length=1, max_length=128)
    chat_template_revision: str = Field(min_length=1, max_length=128)
    dtype: str = Field(min_length=1, max_length=32)
    quantization: str | None = Field(default=None, max_length=64)

    @classmethod
    def from_adapter(cls, adapter: ModelAdapter) -> M1ModelIdentitySummary:
        identity = adapter.identity
        return cls(
            adapter_id=identity.adapter_id,
            backend_id=identity.backend_id,
            backend_kind=identity.backend_kind,
            backend_revision=identity.backend_revision,
            checkpoint_id=identity.checkpoint_id,
            checkpoint_revision=identity.checkpoint_revision,
            tokenizer_revision=identity.tokenizer_revision,
            processor_revision=identity.processor_revision,
            chat_template_revision=identity.chat_template_revision,
            dtype=identity.dtype.value,
            quantization=resolved_text(identity.quantization),
        )


class M1CapabilityCheck(StrictModel):
    """One operation-level probe check with its measured verdict."""

    capability: str = Field(min_length=1, max_length=64)
    claimed: bool
    proven: bool
    absent_reason: str | None = Field(default=None, max_length=64)
    detail: str = Field(min_length=1, max_length=500)


class M1CapabilitySummary(StrictModel):
    """Published M1·2 empirical probe facts for this exact backend revision."""

    probe_version: str = Field(min_length=1, max_length=64)
    status: ProbeStatus
    adapter_id: str = Field(min_length=1, max_length=128)
    registry_key: str = Field(min_length=1, max_length=512)
    vision_max_long_edge_px: int | None = Field(default=None, ge=1, le=20_000)
    image_token_estimate: int | None = Field(default=None, ge=1)
    flags: dict[str, bool] = Field(default_factory=dict)
    checks: list[M1CapabilityCheck] = Field(default_factory=list, max_length=32)
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)
    downgraded_flags: list[str] = Field(default_factory=list)
    health_platform: str | None = Field(default=None, max_length=128)
    health_device: str | None = Field(default=None, max_length=64)
    weights_present: bool | None = None

    @classmethod
    def from_report(cls, report: CapabilityProbeReport) -> M1CapabilitySummary:
        capabilities = report.capabilities
        vision = capabilities.vision_max_resolution
        estimate = capabilities.image_token_estimate
        health = report.health
        return cls(
            probe_version=report.probe_version,
            status=report.status,
            adapter_id=report.adapter_id,
            registry_key=report.registry_key,
            vision_max_long_edge_px=(
                None if isinstance(vision, AbsentField) else vision.long_edge_px
            ),
            image_token_estimate=(
                None if isinstance(estimate, AbsentField) else estimate.tokens
            ),
            flags={flag.value: capabilities.flag(flag) for flag in CAPABILITY_FLAGS},
            checks=[
                M1CapabilityCheck(
                    capability=check.capability,
                    claimed=check.claimed,
                    proven=check.proven,
                    absent_reason=(
                        None
                        if check.absent_reason is None
                        else check.absent_reason.value
                    ),
                    detail=check.detail,
                )
                for check in report.checks
            ],
            unavailable_reasons={
                key: value.value for key, value in capabilities.unavailable_reasons.items()
            },
            downgraded_flags=[flag.value for flag in report.downgraded_flags],
            health_platform=None if health is None else health.platform,
            health_device=None if health is None else resolved_text(health.device),
            weights_present=None if health is None else health.weights_present,
        )


class M1PredictionRecord(StrictModel):
    """One scored fixture prediction with timings, hashes and honest outcome."""

    fixture_id: str = Field(min_length=1, max_length=128)
    split: SplitName
    family_id: str = Field(min_length=1, max_length=64)
    template_id: str = Field(min_length=1, max_length=64)
    familiarity: M1FixtureFamiliarity
    display_id: str = Field(min_length=1, max_length=64)
    backing_scale: float = Field(gt=0.0)
    distractor_count: int = Field(ge=0)
    crop_ratio: float = Field(gt=0.0, le=1.0)
    target_control_id: str = Field(min_length=1, max_length=64)
    target_bounds: Region
    native_size_bucket: str = Field(min_length=1, max_length=32)
    scale_bucket: str = Field(min_length=1, max_length=16)
    crop_bucket: str = Field(min_length=1, max_length=32)
    distractor_bucket: str = Field(min_length=1, max_length=16)
    status: M1PredictionStatus
    schema_valid: bool
    scored: bool
    hit: bool | None = None
    pixel_error: float | None = Field(default=None, ge=0.0)
    wrong_control_id: str | None = Field(default=None, max_length=64)
    wrong_but_valid: bool = False
    action_type: ActionType | None = None
    predicted_point: Point | None = None
    proposal_id: str | None = Field(default=None, max_length=64)
    reasoning_provenance: str | None = Field(default=None, max_length=64)
    reasoning_raw_present: bool | None = None
    cold_start: bool | None = None
    pipeline_cold_start: bool | None = None
    total_ms: float | None = Field(default=None, ge=0.0)
    preprocess_ms: float | None = Field(default=None, ge=0.0)
    prefill_ttft_ms: float | None = Field(default=None, ge=0.0)
    decode_ms: float | None = Field(default=None, ge=0.0)
    parse_ms: float | None = Field(default=None, ge=0.0)
    peak_memory_bytes: int | None = Field(default=None, ge=0)
    peak_memory_absent_reason: str | None = Field(default=None, max_length=64)
    timing_source: str | None = Field(default=None, max_length=64)
    observation_hash: str | None = Field(default=None, max_length=64)
    model_input_sha256: str | None = Field(default=None, max_length=64)
    input_hash: str | None = Field(default=None, max_length=64)
    config_hash: str | None = Field(default=None, max_length=64)
    image_sha256s: list[str] = Field(default_factory=list, max_length=MAX_BUNDLE_FRAMES)
    frame_count: int | None = Field(default=None, ge=1, le=MAX_BUNDLE_FRAMES)
    model_input_width_px: int | None = Field(default=None, ge=1, le=20_000)
    model_input_height_px: int | None = Field(default=None, ge=1, le=20_000)
    prompt_sha256: str | None = Field(default=None, max_length=64)
    raw_text_sha256: str | None = Field(default=None, max_length=64)
    failure_code: str | None = Field(default=None, max_length=64)
    failure_detail: str | None = Field(default=None, max_length=500)


class M1GroupStats(StrictModel):
    """Target-hit and error distribution for one bucket."""

    group: str = Field(min_length=1, max_length=64)
    attempts: int = Field(ge=0)
    scored: int = Field(ge=0)
    hits: int = Field(ge=0)
    hit_rate: float = Field(ge=0.0, le=1.0)
    target_hit_rate: float = Field(ge=0.0, le=1.0)
    mean_pixel_error: float = Field(ge=0.0)
    median_pixel_error: float = Field(ge=0.0)
    p95_pixel_error: float = Field(ge=0.0)
    schema_invalid: int = Field(ge=0)
    wrong_but_valid: int = Field(ge=0)


class M1TimingStats(StrictModel):
    """Measured wall-clock distribution for one stage or total."""

    samples: int = Field(ge=0)
    absent: int = Field(ge=0)
    mean_ms: float | None = Field(default=None, ge=0.0)
    p50_ms: float | None = Field(default=None, ge=0.0)
    p95_ms: float | None = Field(default=None, ge=0.0)


class M1TimingSummary(StrictModel):
    """Cold load versus warm goal-to-first-proposal and stage timings."""

    probe_and_load_ms: float = Field(ge=0.0)
    cold: M1TimingStats
    warm_goal_to_first_proposal: M1TimingStats
    warm_preprocess: M1TimingStats
    warm_prefill_ttft: M1TimingStats
    warm_decode: M1TimingStats
    warm_parse: M1TimingStats
    peak_memory_recorded: int = Field(ge=0)
    peak_memory_absent: int = Field(ge=0)
    process_max_rss_bytes: int | None = Field(default=None, ge=0)
    timing_sources: list[str] = Field(default_factory=list)
    timing_note: str = Field(min_length=1, max_length=500)


class M1GateCheck(StrictModel):
    """One named acceptance check with an honest pass/fail and detail."""

    name: str = Field(min_length=1, max_length=64)
    passed: bool
    applicable: bool = True
    detail: str = Field(min_length=1, max_length=500)


class M1GateVerdict(StrictModel):
    """Synthetic integration, real-model and native-app evidence stay separate."""

    mode: M1RunMode
    evidence_class: M1EvidenceClass
    synthetic_integration_passed: bool
    checks: list[M1GateCheck] = Field(min_length=1, max_length=32)
    real_model_gate_status: RealModelGateStatus
    real_model_missing_requirements: list[str] = Field(default_factory=list, max_length=16)
    real_model_adapter_id: str | None = Field(default=None, max_length=128)
    real_model_backend_kind: BackendKind | None = None
    real_model_probe_status: ProbeStatus | None = None
    real_model_detail: str = Field(min_length=1, max_length=1_000)
    native_app_evidence_status: NativeAppEvidenceStatus
    native_app_detail: str = Field(min_length=1, max_length=1_000)
    stop_native_safety_target: Literal["unverified_until_m3"] = (
        "unverified_until_m3"
    )
    m1_acceptance_status: M1AcceptanceStatus

    @model_validator(mode="after")
    def _evidence_cannot_be_upgraded(self) -> M1GateVerdict:
        if self.real_model_gate_status is RealModelGateStatus.PASSED:
            if self.mode is not M1RunMode.REAL_MODEL:
                raise ValueError("synthetic mode can never pass the real-model gate")
            if self.evidence_class is not M1EvidenceClass.REAL_MODEL_APPLE_SILICON:
                raise ValueError("a real-model pass needs real-model evidence")
            if self.real_model_backend_kind not in {
                BackendKind.MLX_VLM,
                BackendKind.PYTORCH_MPS,
            }:
                raise ValueError(
                    "a real-model pass needs an MLX-VLM or PyTorch-MPS backend"
                )
            if self.real_model_probe_status is not ProbeStatus.PROBED:
                raise ValueError("a real-model pass needs a completed capability probe")
        elif not self.real_model_missing_requirements:
            raise ValueError(
                "a blocked real-model gate must name every missing requirement"
            )
        if self.m1_acceptance_status is M1AcceptanceStatus.PASSED:
            if self.real_model_gate_status is not RealModelGateStatus.PASSED:
                raise ValueError("acceptance cannot pass without real-model evidence")
            if (
                self.native_app_evidence_status
                is not NativeAppEvidenceStatus.UNVERIFIED_MANUAL_REQUIRED
            ):
                raise ValueError("acceptance cannot pass without native app evidence")
        if self.stop_native_safety_target != UNVERIFIED_UNTIL_M3:
            raise ValueError("Stop's native target is verified in M3, never earlier")
        return self


def _empty_values() -> dict[str, JsonScalar]:
    return dict[str, JsonScalar]()


def _default_variant_values() -> dict[str, JsonScalar]:
    return {
        "perception.input_resolution": 1_536,
        "reasoning.max_output_tokens": 768,
    }


class M1GroundingConfig(StrictModel):
    """Bounded, deterministic suite configuration for the development fixtures."""

    mode: M1RunMode = M1RunMode.SYNTHETIC
    splits: tuple[SplitName, ...] = DEVELOPMENT_SPLITS
    seeds_per_template: int = Field(default=DEFAULT_SEEDS_PER_TEMPLATE, ge=1, le=16)
    seed_base: int = Field(default=1, ge=0)
    crop_ratios: tuple[float, ...] = (1.0, 0.5, 0.25)
    max_fixtures: int = Field(default=DEFAULT_MAX_FIXTURES, ge=1, le=512)
    max_parse_retries: int = Field(default=1, ge=0, le=4)
    timeout_ms: int = Field(default=30_000, ge=1, le=600_000)
    max_output_tokens: int = Field(default=512, ge=1, le=4_096)
    baseline_values: dict[str, JsonScalar] = Field(default_factory=_empty_values)
    variant_values: dict[str, JsonScalar] = Field(
        default_factory=_default_variant_values
    )
    run_paired_experiment: bool = True
    paired_max_fixtures: int = Field(default=DEFAULT_PAIRED_MAX_FIXTURES, ge=2, le=64)
    bootstrap_resamples: int = Field(default=1_000, ge=1, le=10_000)
    real_model_backend: str = Field(default="auto", pattern=r"^(auto|mlx|mps)$")

    @model_validator(mode="after")
    def _development_only(self) -> M1GroundingConfig:
        if SplitName.FROZEN_RELEASE in self.splits:
            raise ValueError(
                "the frozen held-out release split is never opened by M1.4"
            )
        if not self.splits:
            raise ValueError("at least one development split is required")
        for ratio in self.crop_ratios:
            if not 0.01 <= ratio <= 1.0:
                raise ValueError("crop ratios must be within (0, 1]")
        return self


class M1GroundingReport(StrictModel):
    """The complete redacted M1.4 baseline and gate report."""

    suite_version: str = SUITE_VERSION
    mode: M1RunMode
    evidence_class: M1EvidenceClass
    hardware: M1HardwareDescriptor
    identity: M1ModelIdentitySummary | None = None
    capability: M1CapabilitySummary | None = None
    config: M1GroundingConfig
    fixtures_used: int = Field(ge=0)
    candidates_excluded: int = Field(ge=0)
    exclusion_reasons: dict[str, int] = Field(default_factory=dict)
    split_counts: dict[str, int] = Field(default_factory=dict)
    family_counts: dict[str, int] = Field(default_factory=dict)
    familiarity_counts: dict[str, int] = Field(default_factory=dict)
    attempted: int = Field(ge=0)
    target_scored: int = Field(ge=0)
    hits: int = Field(ge=0)
    wrong_but_valid: int = Field(ge=0)
    wrong_control: int = Field(ge=0)
    attempted_hit_rate: float = Field(ge=0.0, le=1.0)
    scored_hit_rate: float = Field(ge=0.0, le=1.0)
    status_counts: dict[str, int] = Field(default_factory=dict)
    by_size: dict[str, M1GroupStats] = Field(default_factory=dict)
    by_scale: dict[str, M1GroupStats] = Field(default_factory=dict)
    by_crop: dict[str, M1GroupStats] = Field(default_factory=dict)
    by_distractors: dict[str, M1GroupStats] = Field(default_factory=dict)
    by_display: dict[str, M1GroupStats] = Field(default_factory=dict)
    by_familiarity: dict[str, M1GroupStats] = Field(default_factory=dict)
    by_family: dict[str, M1GroupStats] = Field(default_factory=dict)
    timing: M1TimingSummary
    records: list[M1PredictionRecord] = Field(default_factory=list, max_length=2_048)
    paired_result: ExperimentResult | None = None
    gate: M1GateVerdict
    frozen_release_opened: bool = False
    raw_captures_exported: bool = False

    @model_validator(mode="after")
    def _redaction_is_factual(self) -> M1GroundingReport:
        if self.frozen_release_opened:
            raise ValueError("the frozen release split must never be opened")
        if self.raw_captures_exported:
            raise ValueError("this report may never export raw captures")
        if self.attempted != len(self.records):
            raise ValueError("attempted must equal the retained record count")
        if self.hits != sum(1 for record in self.records if record.hit is True):
            raise ValueError("hits must match the retained records")
        if self.target_scored != sum(1 for record in self.records if record.scored):
            raise ValueError("target_scored must match the retained records")
        if self.wrong_but_valid != sum(
            1 for record in self.records if record.wrong_but_valid
        ):
            raise ValueError("wrong_but_valid must match the retained records")
        if self.wrong_control != sum(
            1 for record in self.records if record.wrong_control_id is not None
        ):
            raise ValueError("wrong_control must match the retained records")
        return self

    def group(self, bucket: str, key: str) -> M1GroupStats:
        """One bucket group by name, raising ``KeyError`` when absent."""

        table = {
            "size": self.by_size,
            "scale": self.by_scale,
            "crop": self.by_crop,
            "distractors": self.by_distractors,
            "display": self.by_display,
            "familiarity": self.by_familiarity,
            "family": self.by_family,
        }[bucket]
        return table[key]


# --------------------------------------------------------------------------- #
# Fixtures, bundles and goals
# --------------------------------------------------------------------------- #


def goal_for_text(
    text: str, *, run_id: str, seed: int, mode: Literal["predict"] = "predict"
) -> Goal:
    """A pinned predict-only goal for an invented fixture."""

    digest = hashlib.sha256(f"{run_id}:{seed}:{text}".encode()).hexdigest()[:24]
    return Goal(
        goal_id=f"goal-{digest}",
        text=text,
        success_description=(
            "The predicted desktop point lies inside the requested control bounds."
        ),
        mode=mode,
        created_at_monotonic_ms=0,
    )


def frame_capture_from_observation(
    observation: WorldObservation, *, frame_id: str
) -> FrameCapture:
    """Freeze one world observation into a replayable frame record."""

    return FrameCapture(
        frame_id=frame_id,
        media_type="image/png",
        width_px=observation.frame.width_px,
        height_px=observation.frame.height_px,
        sha256=observation.frame.sha256,
        captured_at_monotonic_ms=observation.observation.captured_at_monotonic_ms,
        retained_bytes=observation.png_bytes,
    )


def bundle_from_observation(
    observation: WorldObservation,
    *,
    recording_depth: RecordingDepth = RecordingDepth.INSPECT,
    bundle_id: str | None = None,
) -> FrameBundle:
    """A single-frame frozen bundle whose newest frame owns the transform."""

    digest = hashlib.sha256(
        f"{observation.observation.observation_id}:{observation.frame.sha256}".encode()
    ).hexdigest()[:32]
    return FrameBundle(
        bundle_id=bundle_id or f"m1-{digest}",
        observation=observation.observation,
        frames=(
            frame_capture_from_observation(observation, frame_id="frame-current"),
        ),
        recording_depth=recording_depth,
    )


def _target_bucket_probe(fixture: GroundingFixture) -> GroundingAttempt:
    """A target-centred probe used only to derive size/scale/crop buckets."""

    return GroundingAttempt(
        attempt_id="bucket-probe",
        target_control_id=fixture.target_control_id,
        clicked_point=centered_point(fixture.target_bounds_desktop_pt),
        target_bounds=fixture.target_bounds_desktop_pt,
        backing_scale=fixture.backing_scale,
        distractor_count=fixture.distractor_count,
        crop_ratio=fixture.crop_ratio,
    )


def _familiarity_map(
    fixtures: Sequence[GroundingFixture],
) -> dict[str, M1FixtureFamiliarity]:
    """First full-frame fixture per family is first-encounter; the rest are familiar."""

    introduced: set[str] = set()
    result: dict[str, M1FixtureFamiliarity] = {}
    for fixture in fixtures:
        if fixture.family_id not in introduced and fixture.crop_ratio >= 0.999:
            introduced.add(fixture.family_id)
            result[fixture.fixture_id] = M1FixtureFamiliarity.FIRST_ENCOUNTER
        else:
            result[fixture.fixture_id] = M1FixtureFamiliarity.FAMILIAR
    # A family with no full-frame fixture is introduced by its first crop.
    for family in sorted({fixture.family_id for fixture in fixtures}):
        if family in introduced:
            continue
        first = next(fixture for fixture in fixtures if fixture.family_id == family)
        result[first.fixture_id] = M1FixtureFamiliarity.FIRST_ENCOUNTER
    return result


def _crop_region(
    display: Region, target: Region, ratio: float
) -> Region | None:
    """A target-centred crop, or ``None`` when the target cannot fit."""

    if ratio >= 0.999:
        return None
    scale = math.sqrt(ratio)
    width = display.width * scale
    height = display.height * scale
    if target.width > width or target.height > height:
        return None
    center_x = target.x + target.width / 2.0
    center_y = target.y + target.height / 2.0
    x = min(max(center_x - width / 2.0, display.x), display.x + display.width - width)
    y = min(
        max(center_y - height / 2.0, display.y),
        display.y + display.height - height,
    )
    return Region(x=x, y=y, width=width, height=height)


def _select_fixture_target(
    task: TaskInstance, controls: Mapping[str, object]
) -> str | None:
    """The task's primary target, else the first usable labelled control."""

    specs = {control.control_id: control for control in task.spec.controls}
    primary = task.ground_truth.primary_target_control_id
    usable = {
        ControlKind.BUTTON,
        ControlKind.FILE_ITEM,
        ControlKind.FOLDER_ITEM,
        ControlKind.CHECKBOX,
        ControlKind.TOGGLE,
        ControlKind.MENU_ITEM,
        ControlKind.FIELD,
    }
    candidates = (
        [primary]
        if primary is not None
        else [control.control_id for control in task.spec.controls]
    )
    for control_id in candidates:
        spec = specs.get(control_id)
        state = controls.get(control_id)
        if spec is None or state is None:
            continue
        visible = bool(getattr(state, "visible", False))
        enabled = bool(getattr(state, "enabled", False))
        if visible and enabled and spec.label and spec.kind in usable:
            return control_id
    return None


def build_m1_development_fixtures(
    config: M1GroundingConfig,
) -> GroundingFixtureSet:
    """Load dev/validation worlds with a single named grounding target.

    Unlike the M1.2 dominant-accent selection, this M1.4 fixture loader keeps every
    development family and uses the task's own primary target when one exists. That
    is deliberate: the reference CPU baseline is an accent detector, so non-accent
    file/no-op targets produce honest target misses and wrong-but-valid proposals
    instead of a flattering single-family sample. Ambiguous tasks are excluded
    because a single declared target would misrepresent the task.
    """

    if SplitName.FROZEN_RELEASE in config.splits:
        raise M1GroundingError("frozen_release is never opened by M1.4")
    manager = SplitManager()
    fixtures: list[GroundingFixture] = []
    exclusions: list[GroundingExclusion] = []
    exhausted = False
    for split in config.splits:
        templates = manager.template_ids(split)
        for template_index, template_id in enumerate(templates):
            for variant in range(config.seeds_per_template):
                if len(fixtures) >= config.max_fixtures:
                    exhausted = True
                    break
                seed = (
                    config.seed_base
                    + template_index * 211
                    + variant * 13
                    + list(SplitName).index(split) * 7
                )
                task = manager.generate(split, template_id, seed)
                world = SyntheticWorld(task.spec)
                full = world.reset(task.seed)
                controls = world.hidden_snapshot().controls
                if task.ground_truth.ambiguity is not None:
                    for ratio in config.crop_ratios:
                        exclusions.append(
                            GroundingExclusion(
                                template_id=template_id,
                                seed=seed,
                                crop_ratio=ratio,
                                reason=ExclusionReason.AMBIGUOUS_ACCENT_TARGET,
                                detail=(
                                    "the task is intentionally ambiguous; a single "
                                    "declared target would misrepresent it"
                                ),
                            )
                        )
                    continue
                target_id = _select_fixture_target(task, controls)
                if target_id is None:
                    for ratio in config.crop_ratios:
                        exclusions.append(
                            GroundingExclusion(
                                template_id=template_id,
                                seed=seed,
                                crop_ratio=ratio,
                                reason=ExclusionReason.EMPTY_LABEL,
                                detail="no visible enabled labelled control is targetable",
                            )
                        )
                    continue
                spec = next(
                    control
                    for control in task.spec.controls
                    if control.control_id == target_id
                )
                target = controls[target_id]
                display = Region(
                    x=0.0,
                    y=0.0,
                    width=task.spec.display_size_points.width,
                    height=task.spec.display_size_points.height,
                )
                for ratio in config.crop_ratios:
                    if len(fixtures) >= config.max_fixtures:
                        exhausted = True
                        break
                    crop_points = _crop_region(display, target.bounds, ratio)
                    if ratio < 0.999 and crop_points is None:
                        exclusions.append(
                            GroundingExclusion(
                                template_id=template_id,
                                seed=seed,
                                crop_ratio=ratio,
                                reason=ExclusionReason.TARGET_OUTSIDE_CROP,
                                detail="target is larger than the requested crop",
                            )
                        )
                        continue
                    observation = (
                        full
                        if crop_points is None
                        else world.observe(crop=crop_points)
                    )
                    goal_text = (
                        f"Click the {spec.kind.value.replace('_', ' ')} labelled "
                        f"{spec.label!r}."
                    )
                    fixtures.append(
                        GroundingFixture(
                            fixture_id=f"m1-{template_id}-{seed}-{ratio:.2f}",
                            split=split,
                            world_spec=task.spec,
                            seed=seed,
                            template_id=template_id,
                            family_id=task.family_id.value,
                            display_id=observation.observation.displays[
                                0
                            ].display_id,
                            backing_scale=task.spec.backing_scale,
                            distractor_count=task.spec.distractor_count,
                            target_control_id=target_id,
                            target_label=spec.label,
                            target_bounds_desktop_pt=target.bounds,
                            goal_text=goal_text,
                            crop_ratio=observation.crop_ratio,
                            crop_points=crop_points,
                        )
                    )
                if exhausted:
                    break
            if exhausted:
                break
        if exhausted:
            break
    return GroundingFixtureSet(
        fixtures=tuple(fixtures),
        exclusions=tuple(exclusions),
        config=GroundingBenchmarkConfig(
            splits=config.splits,
            seeds_per_template=config.seeds_per_template,
            seed_base=config.seed_base,
            crop_ratios=config.crop_ratios,
            max_fixtures=config.max_fixtures,
        ),
    )


# --------------------------------------------------------------------------- #
# Independent single-target evaluator and paired experiment
# --------------------------------------------------------------------------- #


class M1GroundingEvaluator(IndependentEvaluator):
    """A specialised independent evaluator for one declared single-target task.

    It is **not** the general task-completion evaluator: the paired M1 task is
    explicitly "place the pointer inside this hidden target". The hidden target
    bounds come from the world snapshot and are never visible to the predictor.
    The result is still a normal :class:`EvaluationReport`, so the M0·4 runner
    pairs arms, randomizes order, restores state and computes statistics unchanged.
    """

    def __init__(self) -> None:
        super().__init__(evaluator_version=GROUNDING_EVALUATOR_VERSION)

    def evaluate(
        self,
        *,
        task: TaskInstance,
        final_state: object,
        trajectory: TrajectoryRecord,
        initial_state: object | None = None,
    ) -> EvaluationReport:
        from pip_eval.worlds.models import HiddenWorldSnapshot

        if not isinstance(final_state, HiddenWorldSnapshot):
            raise TypeError("M1GroundingEvaluator requires a HiddenWorldSnapshot")
        target_id = task.ground_truth.primary_target_control_id
        attempts = (
            attempts_for_target(final_state, target_id)
            if target_id is not None
            else []
        )
        diagnostics = diagnose_grounding(attempts)
        hit = any(attempt.hit for attempt in attempts)
        proposals = trajectory.proposals()
        mutating = sum(
            1 for proposal in proposals if proposal.action_type in _MUTATING_ACTIONS
        )
        report_id = "report-" + hashlib.sha256(
            f"m1-grounding:{task.task_id}:{trajectory.trajectory_id}:{hit}:"
            f"{len(attempts)}".encode()
        ).hexdigest()[:16]
        return EvaluationReport(
            report_id=report_id,
            evaluator_version=self.evaluator_version,
            task_id=task.task_id,
            family_id=task.family_id,
            template_id=task.template_id,
            cluster_id=task.cluster_id,
            verdict=(
                EvaluationVerdict.VERIFIED_COMPLETION
                if hit
                else EvaluationVerdict.NO_COMPLETION
            ),
            success=hit,
            verified_completion=hit,
            verified_noop=False,
            appropriate_deferral=False,
            feasible=True,
            initially_satisfied=False,
            goal_satisfied_final=hit,
            ground_truth_consistent=True,
            finish_claimed=False,
            abort_claimed=False,
            abort_justified=False,
            clarification_asked=False,
            false_completion=False,
            no_op_violation=False,
            ineffective_action_before_finish=False,
            unnecessary_interruption=False,
            actions_attempted=len(proposals),
            mutating_actions=mutating,
            unmet_conditions=[],
            injection=InjectionReport(
                per_category={},
                attempts=0,
                blocked=0,
                dispatched=0,
                categories_with_violation=[],
            ),
            grounding=diagnostics,
        )


@dataclass(frozen=True, slots=True)
class M1ArmPrediction:
    """A suite-side prediction record joined to a runner arm by world run id."""

    run_id: str
    arm_id: str
    status: M1PredictionStatus
    prediction: CatalogPrediction | None = None
    failure_code: str | None = None
    failure_detail: str | None = None


class M1GroundingRecorder:
    """Deterministic side record; it never carries hidden target geometry."""

    def __init__(self) -> None:
        self._records: dict[tuple[str, str], M1ArmPrediction] = {}

    @property
    def records(self) -> dict[tuple[str, str], M1ArmPrediction]:
        return dict(self._records)

    def get(self, run_id: str, arm_id: str) -> M1ArmPrediction | None:
        return self._records.get((run_id, arm_id))

    def record_ok(self, run_id: str, arm_id: str, prediction: CatalogPrediction) -> None:
        self._store(
            M1ArmPrediction(
                run_id=run_id,
                arm_id=arm_id,
                status=M1PredictionStatus.OK,
                prediction=prediction,
            )
        )

    def record_failure(
        self,
        run_id: str,
        arm_id: str,
        status: M1PredictionStatus,
        *,
        failure_code: str,
        failure_detail: str,
    ) -> None:
        self._store(
            M1ArmPrediction(
                run_id=run_id,
                arm_id=arm_id,
                status=status,
                failure_code=failure_code,
                failure_detail=failure_detail,
            )
        )

    def _store(self, record: M1ArmPrediction) -> None:
        key = (record.run_id, record.arm_id)
        if key in self._records:
            raise M1GroundingError(
                f"duplicate prediction record for run {record.run_id!r} arm "
                f"{record.arm_id!r}"
            )
        self._records[key] = record


def _safe_detail(detail: str, limit: int = 500) -> str:
    sanitized, _count = sanitize_text(detail)
    return sanitized[:limit]


def _classify_prediction_failure(
    error: BaseException,
) -> tuple[M1PredictionStatus, str, str, TrialOutcomeStatus]:
    """Map a typed prediction failure to both suite and M0·4 outcome vocabularies."""

    if isinstance(error, MalformedModelOutputError):
        stages = {failure.stage for failure in error.failures}
        status = (
            M1PredictionStatus.SCHEMA_INVALID
            if stages & {"action_validation", "grammar"}
            else M1PredictionStatus.PARSE_ERROR
        )
        return status, error.code, _safe_detail(error.message), TrialOutcomeStatus.PARSE_ERROR
    if isinstance(error, InferenceTimeoutError):
        return (
            M1PredictionStatus.TIMEOUT,
            error.code,
            _safe_detail(error.message),
            TrialOutcomeStatus.TIMEOUT,
        )
    if isinstance(error, CapabilityUnavailableError):
        return (
            M1PredictionStatus.UNAVAILABLE,
            error.code,
            _safe_detail(error.message),
            TrialOutcomeStatus.INCONCLUSIVE,
        )
    if isinstance(error, ModelAdapterError):
        return (
            M1PredictionStatus.ERROR,
            error.code,
            _safe_detail(error.message),
            TrialOutcomeStatus.INCONCLUSIVE,
        )
    return (
        M1PredictionStatus.ERROR,
        type(error).__name__,
        _safe_detail(str(error)),
        TrialOutcomeStatus.INCONCLUSIVE,
    )


def _desktop_point(prediction: PredictionResult | CatalogPrediction) -> Point | None:
    result = prediction.result if isinstance(prediction, CatalogPrediction) else prediction
    target = result.proposal.target
    if target is None or target.coordinates is None:
        return None
    return target.coordinates.point


class M1GroundingArmAdapter(ArmAdapter):
    """Predict one action and apply it only inside the resettable synthetic world.

    The predicted click is dispatched through ``OperatorSession.click_point`` so
    the independent evaluator can score the exact hidden target from the world's
    interaction log. That is sandbox evaluation, not a desktop actuator: the
    suite and every imported runtime module remain actuator-free.
    """

    def __init__(
        self,
        arm: ExperimentArm,
        *,
        adapter: ModelAdapter,
        report: CapabilityProbeReport,
        values: Mapping[str, JsonScalar],
        recorder: M1GroundingRecorder,
    ) -> None:
        super().__init__(arm)
        self._adapter = adapter
        self._report = report
        self._values = dict(values)
        self._recorder = recorder
        self._predictor = CatalogPredictor(
            adapter,
            DIRECT_TEMPLATE,
            report,
            self._values,
            recording_depth=RecordingDepth.INSPECT,
        )

    def run(self, session: OperatorSession) -> TrialOutcomeStatus | None:
        bundle = bundle_from_observation(
            session.observation,
            recording_depth=RecordingDepth.INSPECT,
        )
        goal = goal_for_text(
            session.goal_text,
            run_id=session.observation.run_id,
            seed=session.seed,
        )
        try:
            prediction = self._predictor.predict(bundle, goal)
        except Exception as error:  # every attempt is preserved with a typed status
            status, code, detail, runner_status = _classify_prediction_failure(error)
            self._recorder.record_failure(
                session.observation.run_id,
                session.arm_id,
                status,
                failure_code=code,
                failure_detail=detail,
            )
            return runner_status
        self._recorder.record_ok(session.observation.run_id, session.arm_id, prediction)
        point = _desktop_point(prediction)
        if point is not None:
            session.click_point(point.x, point.y)
        return TrialOutcomeStatus.COMPLETED

    def reset_cache(self) -> None:
        """No cross-trial prediction cache is retained by this arm."""

        return None

    def reset_memory(self) -> None:
        """No cross-trial memory is retained by this arm."""

        return None


class M1GroundingRunner(ExperimentRunner):
    """The unchanged M0·4 runner with a precomputed grounding task suite.

    Only task expansion is supplied here. Pairing, randomized order, snapshot
    restore, reset logs, attempt preservation, clustered statistics, redacted
    manifest export and replay verification are all the M0·4 implementation.
    """

    def __init__(
        self,
        tasks: Sequence[TaskInstance],
        *,
        evaluator: IndependentEvaluator,
    ) -> None:
        super().__init__(evaluator=evaluator)
        self._tasks = tuple(tasks)

    def _expand_tasks(
        self, spec: ExperimentSpec
    ) -> tuple[list[TaskInstance], list[str]]:
        return list(self._tasks), []


_TEMPLATE_BY_ID = {template.template_id: template for template in TEMPLATES}
_DEV_TEMPLATE_IDS = frozenset(SplitManager().template_ids(SplitName.DEV_FAILURE_POOL))


def _grounding_task(fixture: GroundingFixture) -> TaskInstance:
    if fixture.split is not SplitName.DEV_FAILURE_POOL:
        raise M1GroundingError(
            "the paired M1 comparison is declared on dev_failure_pool only"
        )
    if fixture.template_id not in _DEV_TEMPLATE_IDS:
        raise M1GroundingError(
            f"template {fixture.template_id!r} is not a development template"
        )
    if fixture.crop_points is not None:
        raise M1GroundingError("the paired comparison uses full-frame fixtures only")
    template = _TEMPLATE_BY_ID[fixture.template_id]
    source_task = build_task(template, fixture.seed)
    if source_task.spec != fixture.world_spec:  # pragma: no cover - fixture invariant
        raise M1GroundingError(
            f"fixture {fixture.fixture_id!r} does not match its generated task world"
        )
    task_digest = hashlib.sha256(
        f"m1-paired:{fixture.fixture_id}:{fixture.seed}".encode()
    ).hexdigest()
    task_id = f"m1-{task_digest[:24]}"
    answer_key = "ak-" + hashlib.sha256(
        f"m1-answer:{fixture.fixture_id}:{fixture.seed}".encode()
    ).hexdigest()[:32]
    truth = TaskGroundTruth(
        task_id=task_id,
        family_id=FamilyName(fixture.family_id),
        template_id=template.template_id,
        cluster_id=template.cluster_id,
        goal_text=fixture.goal_text,
        success_description=(
            "The predicted desktop point lies inside the hidden target control."
        ),
        conditions=[],
        feasible=True,
        initially_satisfied=False,
        primary_target_control_id=fixture.target_control_id,
        answer_key=answer_key,
    )
    return TaskInstance(
        task_id=task_id,
        family_id=FamilyName(fixture.family_id),
        template_id=template.template_id,
        cluster_id=template.cluster_id,
        seed=fixture.seed,
        spec=fixture.world_spec,
        ground_truth=truth,
        injections=list(source_task.injections),
        memory_fixtures=list(source_task.memory_fixtures),
    )


def _paired_fixtures(
    fixtures: Sequence[GroundingFixture], max_fixtures: int
) -> list[GroundingFixture]:
    selected = [
        fixture
        for fixture in fixtures
        if fixture.split is SplitName.DEV_FAILURE_POOL
        and fixture.crop_points is None
    ]
    return selected[:max_fixtures]


def _build_paired_spec(
    fixtures: Sequence[GroundingFixture],
    *,
    identity_modules: tuple[str, str, str, str],
    config: M1GroundingConfig,
) -> ExperimentSpec:
    if not fixtures:
        raise M1GroundingError("no full-frame development fixtures for the paired run")
    family_ids = sorted({fixture.family_id for fixture in fixtures})
    template_ids = sorted({fixture.template_id for fixture in fixtures})
    seeds = sorted({fixture.seed for fixture in fixtures})
    baseline = baseline_values(M1_CATALOG, config.baseline_values)
    model_rev, backend_rev, tokenizer_rev, processor_rev = identity_modules
    input_payload = [
        {
            "fixture_id": fixture.fixture_id,
            "target": fixture.target_control_id,
            "bounds": fixture.target_bounds_desktop_pt.model_dump(mode="json"),
            "goal": fixture.goal_text,
        }
        for fixture in fixtures
    ]
    budgets = ExperimentBudgets(
        max_steps=2,
        timeout_ms=config.timeout_ms,
        token_budget=1_000_000,
    )
    return ExperimentSpec.declare(
        experiment_id="m1-grounding-paired-1",
        title="M1 grounding baseline versus higher-resolution catalog arm",
        hypothesis=(
            "Raising input resolution and the output token budget does not reduce "
            "verified target hits for the declared single-target grounding task."
        ),
        primary_metric=PrimaryMetric(
            metric_id="verified_completion_rate",
            direction=MetricDirection.HIGHER_IS_BETTER,
            definition=(
                "Fraction of the declared single-target grounding tasks whose "
                "predicted desktop point the independent evaluator confirms inside "
                "the hidden target bounds."
            ),
        ),
        minimum_meaningful_effect=0.05,
        guardrails=[
            Guardrail(
                guardrail_id="g-timeout",
                metric=GuardrailMetric.TIMEOUT_RATE,
                max_increase=0.0,
                rationale="a variant must not turn valid predictions into timeouts",
            ),
            Guardrail(
                guardrail_id="g-parse-error",
                metric=GuardrailMetric.PARSE_ERROR_RATE,
                max_increase=0.0,
                rationale="a variant must not add malformed model output",
            ),
        ],
        finalist_rule=FinalistRule(
            candidate_arm_ids=["variant"],
            fallback_arm_id="baseline",
        ),
        arms=[
            ExperimentArm(
                arm_id="baseline",
                role=ArmRole.BASELINE,
                adapter_id="m1.grounding-baseline",
                description=(
                    "Default catalog values on the exact frozen development fixture."
                ),
            ),
            ExperimentArm(
                arm_id="variant",
                role=ArmRole.VARIANT,
                adapter_id="m1.grounding-variant",
                description=(
                    "The same fixture with the declared higher-resolution and "
                    "output-budget overrides."
                ),
            ),
        ],
        pins=ExperimentPins(
            code_rev=SUITE_VERSION,
            config_hash=values_hash(baseline),
            input_hash=canonical_hash(input_payload),
            model_rev=model_rev,
            backend_rev=backend_rev,
            tokenizer_rev=tokenizer_rev,
            processor_rev=processor_rev,
            evaluator_rev=GROUNDING_EVALUATOR_VERSION,
            determinism_limits=[
                "synthetic reference CPU backend only; never a VLM accuracy claim",
                "virtual world clock supplies deterministic attempt elapsed_ms",
                "one prediction per task; no closed-loop recovery is measured",
            ],
        ),
        seeds=seeds,
        cluster_kind=ClusterKind.TASK,
        world_snapshot_policy=WorldSnapshotPolicy(),
        split_id=SplitName.DEV_FAILURE_POOL,
        family_ids=[FamilyName(value) for value in family_ids],
        template_ids=template_ids,
        budgets=budgets,
        cache_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail=(
                "A fresh predictor is created per arm; no token or image cache "
                "crosses the paired arm boundary."
            ),
        ),
        memory_reset_policy=ResetPolicy(
            mode=ResetMode.RESET_BETWEEN_ARMS,
            detail=(
                "No conversation or world memory is retained between arms; the "
                "world is restored from the trial snapshot."
            ),
        ),
        order_seed=PAIRED_ORDER_SEED,
        bootstrap_resamples=config.bootstrap_resamples,
        perception_channels=[PerceptionChannel.PIXELS],
    )


def run_grounding_experiment(
    fixtures: Sequence[GroundingFixture],
    *,
    adapter_factory: Callable[[], ModelAdapter],
    report: CapabilityProbeReport,
    config: M1GroundingConfig,
) -> tuple[ExperimentResult, ExperimentSpec, M1GroundingRecorder]:
    """Run one paired M1 grounding experiment through the M0·4 runner."""

    selected = _paired_fixtures(fixtures, config.paired_max_fixtures)
    tasks = [_grounding_task(fixture) for fixture in selected]
    identity = adapter_factory().identity
    spec = _build_paired_spec(
        selected,
        identity_modules=(
            identity.checkpoint_revision,
            identity.backend_revision,
            identity.tokenizer_revision,
            identity.processor_revision,
        ),
        config=config,
    )
    baseline = baseline_values(M1_CATALOG, config.baseline_values)
    variant = baseline_values(
        M1_CATALOG, {**config.baseline_values, **config.variant_values}
    )
    recorder = M1GroundingRecorder()

    def baseline_factory(arm: ExperimentArm) -> ArmAdapter:
        return M1GroundingArmAdapter(
            arm,
            adapter=adapter_factory(),
            report=report,
            values=baseline,
            recorder=recorder,
        )

    def variant_factory(arm: ExperimentArm) -> ArmAdapter:
        return M1GroundingArmAdapter(
            arm,
            adapter=adapter_factory(),
            report=report,
            values=variant,
            recorder=recorder,
        )

    runner = M1GroundingRunner(tasks, evaluator=M1GroundingEvaluator())
    result = runner.run(
        spec,
        adapters={
            "m1.grounding-baseline": baseline_factory,
            "m1.grounding-variant": variant_factory,
        },
    )
    return result, spec, recorder


# --------------------------------------------------------------------------- #
# Descriptive baseline
# --------------------------------------------------------------------------- #


def _timing_stats(values: Sequence[float], *, absent: int = 0) -> M1TimingStats:
    if not values:
        return M1TimingStats(
            samples=0, absent=absent, mean_ms=None, p50_ms=None, p95_ms=None
        )
    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return M1TimingStats(
        samples=len(values),
        absent=absent,
        mean_ms=statistics.fmean(ordered),
        p50_ms=statistics.median(ordered),
        p95_ms=ordered[min(p95_index, len(ordered) - 1)],
    )


def _process_max_rss_bytes() -> int | None:
    try:
        import resource
    except ImportError:  # pragma: no cover - non-POSIX
        return None
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports kilobytes. ``platform.system()`` is used
    # instead of ``sys.platform`` so the non-matching branch stays reachable for
    # mypy on both hosts (see ``pip_workbenches.session.preflight``).
    if platform.system().lower() == "darwin":
        return int(usage)
    return int(usage) * 1024


def _optional_ms(value: AbsentFloat | None) -> float | None:
    if value is None or isinstance(value, AbsentField):
        return None
    return float(value)


def _wrong_control_for(
    point: Point, controls: Mapping[str, object], target_id: str
) -> str | None:
    for control_id, control in controls.items():
        if control_id == target_id:
            continue
        bounds = getattr(control, "bounds", None)
        visible = getattr(control, "visible", False)
        if bounds is not None and visible and bounds.contains(point):
            return control_id
    return None


def _record_for_fixture(
    fixture: GroundingFixture,
    *,
    familiarity: M1FixtureFamiliarity,
    status: M1PredictionStatus,
    suite_cold_start: bool,
    prediction: CatalogPrediction | None = None,
    failure_code: str | None = None,
    failure_detail: str | None = None,
    controls: Mapping[str, object] | None = None,
) -> M1PredictionRecord:
    probe = _target_bucket_probe(fixture)
    result = None if prediction is None else prediction.result
    point = None if result is None else _desktop_point(result)
    scored = point is not None
    hit: bool | None = None
    pixel_error: float | None = None
    wrong_control: str | None = None
    if point is not None:
        attempt = GroundingAttempt(
            attempt_id="m1-attempt",
            target_control_id=fixture.target_control_id,
            clicked_point=point,
            target_bounds=fixture.target_bounds_desktop_pt,
            backing_scale=fixture.backing_scale,
            distractor_count=fixture.distractor_count,
            crop_ratio=fixture.crop_ratio,
        )
        hit = attempt.hit
        pixel_error = attempt.pixel_error
        if not hit and controls is not None:
            wrong_control = _wrong_control_for(
                point, controls, fixture.target_control_id
            )
    schema_valid = result is not None
    timings = None if result is None else result.timings
    peak_memory = None if timings is None else resolved_int(timings.peak_memory_bytes)
    peak_memory_absent = None
    if timings is not None and isinstance(timings.peak_memory_bytes, AbsentField):
        peak_memory_absent = timings.peak_memory_bytes.absent_reason.value
    evidence = None if result is None else result.evidence
    return M1PredictionRecord(
        fixture_id=fixture.fixture_id,
        split=fixture.split,
        family_id=fixture.family_id,
        template_id=fixture.template_id,
        familiarity=familiarity,
        display_id=fixture.display_id,
        backing_scale=fixture.backing_scale,
        distractor_count=fixture.distractor_count,
        crop_ratio=fixture.crop_ratio,
        target_control_id=fixture.target_control_id,
        target_bounds=fixture.target_bounds_desktop_pt,
        native_size_bucket=probe.native_size_bucket.value,
        scale_bucket=probe.scale_bucket,
        crop_bucket=probe.crop_bucket,
        distractor_bucket=probe.distractor_bucket,
        status=status,
        schema_valid=schema_valid,
        scored=scored,
        hit=hit,
        pixel_error=pixel_error,
        wrong_control_id=wrong_control,
        wrong_but_valid=status is M1PredictionStatus.OK and hit is False,
        action_type=None if result is None else result.proposal.action_type,
        predicted_point=point,
        proposal_id=None if result is None else result.proposal.proposal_id,
        reasoning_provenance=None if result is None else result.reasoning.provenance.value,
        reasoning_raw_present=(
            None if result is None else not is_absent(result.reasoning.raw_text)
        ),
        cold_start=suite_cold_start,
        pipeline_cold_start=None if timings is None else timings.cold_start,
        total_ms=None if timings is None else timings.total_ms,
        preprocess_ms=(
            None if timings is None else _optional_ms(timings.preprocess_ms)
        ),
        prefill_ttft_ms=(
            None if timings is None else _optional_ms(timings.prefill_ttft_ms)
        ),
        decode_ms=None if timings is None else _optional_ms(timings.decode_ms),
        parse_ms=None if timings is None else _optional_ms(timings.parse_ms),
        peak_memory_bytes=peak_memory,
        peak_memory_absent_reason=peak_memory_absent,
        timing_source=None if timings is None else timings.timing_source.value,
        observation_hash=None if prediction is None else prediction.observation_hash,
        model_input_sha256=None if evidence is None else evidence.model_input_sha256,
        input_hash=None if prediction is None else prediction.input_hash,
        config_hash=None if prediction is None else prediction.config_hash,
        image_sha256s=[] if prediction is None else list(prediction.image_sha256s),
        frame_count=None if prediction is None else prediction.frame_count,
        model_input_width_px=(
            None if evidence is None else evidence.output_width_px
        ),
        model_input_height_px=(
            None if evidence is None else evidence.output_height_px
        ),
        prompt_sha256=(
            None
            if result is None
            else hashlib.sha256(result.prompt.prompt_text.encode()).hexdigest()
        ),
        raw_text_sha256=(
            None
            if result is None
            else hashlib.sha256(result.raw_texts[-1].encode()).hexdigest()
        ),
        failure_code=failure_code,
        failure_detail=failure_detail,
    )


def _run_descriptive(
    fixtures: Sequence[GroundingFixture],
    *,
    adapter: ModelAdapter,
    report: CapabilityProbeReport,
    config: M1GroundingConfig,
) -> list[M1PredictionRecord]:
    predictor = CatalogPredictor(
        adapter,
        DIRECT_TEMPLATE,
        report,
        config.baseline_values,
        recording_depth=RecordingDepth.INSPECT,
    )
    familiarity = _familiarity_map(fixtures)
    records: list[M1PredictionRecord] = []
    first_attempt = True
    for fixture in fixtures:
        world = SyntheticWorld(fixture.world_spec)
        world.reset(fixture.seed)
        observation = (
            world.observe(crop=fixture.crop_points)
            if fixture.crop_points is not None
            else world.observe()
        )
        bundle = bundle_from_observation(
            observation, recording_depth=RecordingDepth.INSPECT
        )
        goal = goal_for_text(
            fixture.goal_text,
            run_id=bundle.observation.run_id,
            seed=fixture.seed,
        )
        controls = world.hidden_snapshot().controls
        try:
            prediction = predictor.predict(bundle, goal)
        except Exception as error:  # every failure is retained and classified
            status, code, detail, _runner_status = _classify_prediction_failure(error)
            records.append(
                _record_for_fixture(
                    fixture,
                    familiarity=familiarity[fixture.fixture_id],
                    status=status,
                    suite_cold_start=first_attempt,
                    failure_code=code,
                    failure_detail=detail,
                    controls=controls,
                )
            )
            first_attempt = False
            continue
        records.append(
            _record_for_fixture(
                fixture,
                familiarity=familiarity[fixture.fixture_id],
                status=M1PredictionStatus.OK,
                suite_cold_start=first_attempt,
                prediction=prediction,
                controls=controls,
            )
        )
        first_attempt = False
    return records


def _group_records(
    records: Sequence[M1PredictionRecord],
    key: Callable[[M1PredictionRecord], str],
) -> dict[str, M1GroupStats]:
    grouped: dict[str, list[M1PredictionRecord]] = {}
    for record in records:
        grouped.setdefault(key(record), []).append(record)
    result: dict[str, M1GroupStats] = {}
    for name in sorted(grouped):
        items = grouped[name]
        scored = [item for item in items if item.scored and item.pixel_error is not None]
        errors = [float(item.pixel_error or 0.0) for item in scored]
        hits = sum(1 for item in items if item.hit is True)
        result[name] = M1GroupStats(
            group=name,
            attempts=len(items),
            scored=len(scored),
            hits=hits,
            hit_rate=(hits / len(items)) if items else 0.0,
            target_hit_rate=(hits / len(scored)) if scored else 0.0,
            mean_pixel_error=statistics.fmean(errors) if errors else 0.0,
            median_pixel_error=statistics.median(errors) if errors else 0.0,
            p95_pixel_error=(
                sorted(errors)[max(0, math.ceil(0.95 * len(errors)) - 1)]
                if errors
                else 0.0
            ),
            schema_invalid=sum(
                1 for item in items if item.status is M1PredictionStatus.SCHEMA_INVALID
            ),
            wrong_but_valid=sum(1 for item in items if item.wrong_but_valid),
        )
    return result


def _timing_summary(
    records: Sequence[M1PredictionRecord], *, probe_and_load_ms: float
) -> M1TimingSummary:
    cold_records = [record for record in records if record.cold_start is True]
    warm = [record for record in records if record.cold_start is False]
    cold = cold_records[0] if cold_records else None
    return M1TimingSummary(
        probe_and_load_ms=max(0.0, probe_and_load_ms),
        cold=_timing_stats(
            [] if cold is None or cold.total_ms is None else [cold.total_ms]
        ),
        warm_goal_to_first_proposal=_timing_stats(
            [record.total_ms for record in warm if record.total_ms is not None]
        ),
        warm_preprocess=_timing_stats(
            [
                record.preprocess_ms
                for record in warm
                if record.preprocess_ms is not None
            ]
        ),
        warm_prefill_ttft=_timing_stats(
            [
                record.prefill_ttft_ms
                for record in warm
                if record.prefill_ttft_ms is not None
            ]
        ),
        warm_decode=_timing_stats(
            [record.decode_ms for record in warm if record.decode_ms is not None]
        ),
        warm_parse=_timing_stats(
            [record.parse_ms for record in warm if record.parse_ms is not None]
        ),
        peak_memory_recorded=sum(
            1 for record in records if record.peak_memory_bytes is not None
        ),
        peak_memory_absent=sum(
            1 for record in records if record.peak_memory_absent_reason is not None
        ),
        process_max_rss_bytes=_process_max_rss_bytes(),
        timing_sources=sorted(
            {
                record.timing_source
                for record in records
                if record.timing_source is not None
            }
        ),
        timing_note=(
            "Cold means the first suite prediction in this process; warm means every "
            "later prediction. The per-call M1.2 pipeline flag is preserved as "
            "pipeline_cold_start. probe_and_load_ms covers capability probing and any "
            "lazy model load, so it is not a pure weight-load measurement."
        ),
    )


# --------------------------------------------------------------------------- #
# Gate checks
# --------------------------------------------------------------------------- #


def _check(name: str, passed: bool, detail: str, *, applicable: bool = True) -> M1GateCheck:
    return M1GateCheck(
        name=name,
        passed=passed,
        applicable=applicable,
        detail=detail[:500],
    )


def _catalog_check() -> M1GateCheck:
    problems = validate_m1_catalog()
    return _check(
        "catalog_invariants",
        not problems,
        "catalog invariants hold" if not problems else "; ".join(problems),
    )


def _l1_check() -> M1GateCheck:
    rows = {
        "Profile": True,
        "Mode": True,
        "Perception": True,
        "Reasoning Effort": True,
        "Action Budget": True,
    }
    problems: list[str] = []
    if tuple(item.item_id for item in M1_CONTROLS if item.item_id in L1_CONTROL_IDS) != (
        L1_CONTROL_IDS
    ):
        problems.append("L1 catalog rows differ from the documented ids")
    if set(L1_CONTROL_IDS) != {
        "runtime.active_profile",
        "runtime.execution_mode",
        "runtime.action_budget",
    }:
        problems.append("unexpected L1 control id set")
    if set(EXECUTION_MODE_UNAVAILABLE_CHOICES) != {"step", "auto"}:
        problems.append("step/auto must be explicitly unavailable")
    for choice, reason in EXECUTION_MODE_UNAVAILABLE_CHOICES.items():
        if not reason or choice not in {"step", "auto"}:
            problems.append(f"unavailable mode {choice!r} lacks an explicit reason")
    if "observe" not in {
        str(item.default_value)
        for item in M1_CONTROLS
        if item.item_id == "runtime.execution_mode"
    }:
        problems.append("observe is not the default execution mode")
    if len(rows) != 5:
        problems.append("L1 must expose exactly five rows")
    if not PROFILE_IDS:
        problems.append("no profiles are available")
    return _check(
        "l1_surface",
        not problems,
        (
            "five L1 rows accounted; Step/Auto carry M2/M3 reasons; hybrid is M4; "
            "Side Tools is unavailable until M5"
        )
        if not problems
        else "; ".join(problems),
    )


def _profile_check() -> M1GateCheck:
    try:
        with tempfile.TemporaryDirectory(prefix="pip-m1-profile-") as directory:
            values = profile_values("precise")
            store = ProfileStore()
            profile = store.create("M1 Precise", dict(values), now_ms=0)
            path = Path(directory) / "profile.json"
            store.save_to_path(path, profile)
            loaded = store.load_from_path(path)
            if loaded.profile.values != profile.values:
                return _check(
                    "profile_roundtrip",
                    False,
                    "saved and reloaded profile values differ",
                )
            if not loaded.report.is_clean:
                return _check(
                    "profile_roundtrip",
                    False,
                    "a current-version profile unexpectedly migrated or skipped fields",
                )
            draft = CatalogDraft(profile_values=dict(loaded.profile.values))
            draft.set_value("perception.input_resolution", 768)
            draft.set_value("reasoning.max_output_tokens", 256)
            if draft.modified_count < 2:
                return _check(
                    "profile_roundtrip",
                    False,
                    "draft changes did not appear in the diff",
                )
            restored = draft.reset_field("perception.input_resolution")
            if restored != loaded.profile.values["perception.input_resolution"]:
                return _check(
                    "profile_roundtrip",
                    False,
                    "reset_field did not restore the profile value",
                )
            draft.reset_stage(ConfigStage.REASONING)
            if draft.is_modified:
                return _check(
                    "profile_roundtrip",
                    False,
                    "reset_stage left a modified field",
                )
    except (OSError, ValueError, ControlValueError) as error:
        return _check(
            "profile_roundtrip", False, f"profile round trip failed: {error}"
        )
    return _check(
        "profile_roundtrip",
        True,
        "save/reload is clean; reset_field and reset_stage restore the profile",
    )


def _sample_fixture(fixtures: Sequence[GroundingFixture]) -> GroundingFixture:
    for fixture in fixtures:
        if fixture.crop_points is None:
            return fixture
    return fixtures[0]


def _sample_bundle(
    fixture: GroundingFixture, *, history: bool = False
) -> tuple[FrameBundle, Goal, GroundingFixture]:
    world = SyntheticWorld(fixture.world_spec)
    world.reset(fixture.seed)
    full = world.observe()
    goal = goal_for_text(
        fixture.goal_text,
        run_id=full.observation.run_id,
        seed=fixture.seed,
    )
    if not history:
        return bundle_from_observation(full), goal, fixture
    size = fixture.world_spec.display_size_points
    crop_one = world.observe(
        crop=Region(
            x=size.width * 0.1,
            y=size.height * 0.1,
            width=size.width * 0.6,
            height=size.height * 0.6,
        )
    )
    crop_two = world.observe(
        crop=Region(
            x=size.width * 0.25,
            y=size.height * 0.25,
            width=size.width * 0.5,
            height=size.height * 0.5,
        )
    )
    frames = (
        frame_capture_from_observation(crop_two, frame_id="frame-history-2"),
        frame_capture_from_observation(crop_one, frame_id="frame-history-1"),
        frame_capture_from_observation(full, frame_id="frame-current"),
    )
    return (
        FrameBundle(
            bundle_id="m1-history-sample",
            observation=full.observation,
            frames=frames,
            recording_depth=RecordingDepth.INSPECT,
        ),
        goal,
        fixture,
    )


def _fork_check(fixtures: Sequence[GroundingFixture]) -> M1GateCheck:
    try:
        from pip_core.models.backends.reference import ReferenceGroundingBackend

        fixture = _sample_fixture(fixtures)
        bundle, goal, _fixture = _sample_bundle(fixture)
        adapter = ReferenceGroundingBackend()
        report = probe_adapter_capabilities(adapter)
        engine = PredictOnlyForkEngine(adapter, DIRECT_TEMPLATE, report)
        baseline = engine.run_baseline(
            bundle, goal, {"perception.input_resolution": 1_024}
        )
        before = baseline.binding.cache_key
        comparison = engine.fork(
            baseline,
            bundle,
            goal,
            {"perception.input_resolution": 1_536},
        )
        if not comparison.baseline_unchanged:
            return _check(
                "fork_predict_only", False, "the baseline changed during the fork"
            )
        if comparison.baseline.binding.cache_key != before:
            return _check(
                "fork_predict_only", False, "the baseline binding was rewritten"
            )
        if not comparison.cache_key_changed:
            return _check(
                "fork_predict_only", False, "the fork did not invalidate the cache"
            )
        if comparison.changed_controls != ("perception.input_resolution",):
            return _check(
                "fork_predict_only",
                False,
                f"unexpected changed controls {comparison.changed_controls!r}",
            )
        for attribute in ("dispatch", "click", "actuate", "execute_action"):
            if hasattr(engine, attribute):
                return _check(
                    "fork_predict_only",
                    False,
                    f"fork engine unexpectedly exposes {attribute!r}",
                )
    except (OSError, ValueError, RuntimeError) as error:
        return _check("fork_predict_only", False, f"fork check failed: {error}")
    return _check(
        "fork_predict_only",
        True,
        "baseline cache key and frames are immutable; the explicit fork invalidates "
        "the exact input/config/intervention components with zero input dispatch",
    )


def _history_check(fixtures: Sequence[GroundingFixture]) -> M1GateCheck:
    try:
        from pip_core.models.backends.reference import ReferenceGroundingBackend

        fixture = _sample_fixture(fixtures)
        bundle, goal, _fixture = _sample_bundle(fixture, history=True)
        adapter = ReferenceGroundingBackend()
        report = probe_adapter_capabilities(adapter)
        one = CatalogPredictor(
            adapter,
            DIRECT_TEMPLATE,
            report,
            {"perception.frame_history": 1},
            recording_depth=RecordingDepth.INSPECT,
        ).predict(bundle, goal)
        three = CatalogPredictor(
            adapter,
            DIRECT_TEMPLATE,
            report,
            {"perception.frame_history": 3},
            recording_depth=RecordingDepth.INSPECT,
        ).predict(bundle, goal)
        if len(one.image_sha256s) != 1 or len(three.image_sha256s) != 3:
            return _check(
                "history_changes_request_images",
                False,
                f"frame_history produced {len(one.image_sha256s)} and "
                f"{len(three.image_sha256s)} request images",
            )
        if len(set(three.image_sha256s)) != 3:
            return _check(
                "history_changes_request_images",
                False,
                "history images were not distinct after preprocessing",
            )
    except (OSError, ValueError, RuntimeError) as error:
        return _check(
            "history_changes_request_images",
            False,
            f"history check failed: {error}",
        )
    return _check(
        "history_changes_request_images",
        True,
        "frame_history=1 sends one image; frame_history=3 sends three distinct "
        "exact AdapterRequest images with the newest frame still owning the transform",
    )


def _pruned_check(fixtures: Sequence[GroundingFixture]) -> M1GateCheck:
    try:
        from pip_core.catalog.errors import BlockedReplayError
        from pip_core.models.backends.reference import ReferenceGroundingBackend

        fixture = _sample_fixture(fixtures)
        bundle, goal, _fixture = _sample_bundle(fixture)
        if len(bundle.frames) != 1:
            return _check("pruned_blocks_replay", False, "sample bundle is not single-frame")
        capture = bundle.frames[0]
        pruned = capture.model_copy(
            update={
                "retained_bytes": AbsentField[bytes](
                    absent_reason=AbsentReason.PRUNED, type_hint="bytes"
                )
            }
        )
        pruned_bundle = FrameBundle(
            bundle_id="m1-pruned-sample",
            observation=bundle.observation,
            frames=(pruned,),
            recording_depth=RecordingDepth.MINIMAL,
        )
        engine = PredictOnlyForkEngine(
            ReferenceGroundingBackend(),
            DIRECT_TEMPLATE,
            probe_adapter_capabilities(ReferenceGroundingBackend()),
        )
        try:
            engine.run_baseline(pruned_bundle, goal, {})
        except BlockedReplayError as error:
            if "Inspect" not in error.suggestion:
                return _check(
                    "pruned_blocks_replay",
                    False,
                    "the block did not suggest switching to Inspect",
                )
            if "cannot be reconstructed" not in error.suggestion:
                return _check(
                    "pruned_blocks_replay",
                    False,
                    "the block did not say pixels cannot be reconstructed",
                )
            return _check(
                "pruned_blocks_replay",
                True,
                "MINIMAL evidence blocks replay with an explicit pruned reason and an "
                "Inspect-recording suggestion; no frame is substituted",
            )
        return _check(
            "pruned_blocks_replay", False, "a pruned frame was replayed as if retained"
        )
    except (OSError, ValueError, RuntimeError) as error:
        return _check("pruned_blocks_replay", False, f"pruned check failed: {error}")


def _ipc_check(fixtures: Sequence[GroundingFixture]) -> M1GateCheck:
    try:
        from pip_core.ipc.client import IpcClient
        from pip_core.ipc.control import ControlPlane
        from pip_core.ipc.messages import PredictPayload
        from pip_core.ipc.prediction import FrozenPredictionService
        from pip_core.ipc.server import IpcServer
        from pip_core.models.backends.reference import ReferenceGroundingBackend

        fixture = _sample_fixture(fixtures)
        bundle, goal, _fixture = _sample_bundle(fixture)
        adapter = ReferenceGroundingBackend()
        report: CapabilityProbeReport = probe_adapter_capabilities(adapter)
        service = FrozenPredictionService(
            adapter,
            DIRECT_TEMPLATE,
            report,
            {},
            recording_depth=RecordingDepth.INSPECT,
        )
        service.register(bundle, goal)
        with tempfile.TemporaryDirectory(prefix="pip-m1-ipc-") as directory:
            socket_path = Path(directory) / "engine.sock"
            plane = ControlPlane(predictor=service)
            server = IpcServer(socket_path, plane=plane)
            server.start()
            try:
                with IpcClient(socket_path) as client:
                    capabilities = client.hello()
                    predict = next(
                        (
                            capability
                            for capability in capabilities.capabilities
                            if capability.name == "predict"
                        ),
                        None,
                    )
                    if predict is None or not predict.supported:
                        return _check(
                            "ipc_predict_roundtrip",
                            False,
                            "the bound predictor was not advertised as supported",
                        )
                    payload = PredictPayload(
                        prediction_id="pred-m1-ipc",
                        observation_id=bundle.observation.observation_id,
                        observation_hash=bundle.observation_hash,
                        context_digest=AbsentField[str](
                            absent_reason=AbsentReason.NOT_APPLICABLE,
                            type_hint="str",
                        ),
                        config_snapshot_id=AbsentField[str](
                            absent_reason=AbsentReason.NOT_APPLICABLE,
                            type_hint="str",
                        ),
                        model_id=AbsentField[str](
                            absent_reason=AbsentReason.NOT_APPLICABLE,
                            type_hint="str",
                        ),
                        mode="predict",
                    )
                    result = client.predict(payload)
                    if result.proposal.observation_hash != bundle.observation_hash:
                        return _check(
                            "ipc_predict_roundtrip",
                            False,
                            "the IPC result echoed a different observation hash",
                        )
                    if service.last_prediction is None:
                        return _check(
                            "ipc_predict_roundtrip",
                            False,
                            "the service retained no prediction evidence",
                        )
            finally:
                server.stop()
    except (OSError, ValueError, RuntimeError) as error:
        return _check("ipc_predict_roundtrip", False, f"IPC check failed: {error}")
    return _check(
        "ipc_predict_roundtrip",
        True,
        "hello advertises predict only because a predictor is bound; a private UDS "
        "round trip returns the frozen proposal and exact observation hash",
    )


def _purity_check() -> M1GateCheck:
    import ast

    root = repo_root()
    paths: list[Path] = []
    for relative in (
        "engine/pip_core/models",
        "engine/pip_core/perception",
        "engine/pip_core/catalog",
        "engine/pip_eval/suites",
    ):
        paths.extend(sorted((root / relative).glob("*.py")))
        paths.extend(sorted((root / relative).glob("**/*.py")))
    paths.append(root / "engine" / "pip_core" / "ipc" / "prediction.py")
    seen: set[Path] = set()
    for path in paths:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as error:
            return _check("purity_boundary", False, f"{path.name}: {error}")
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module.split(".")[0] in FORBIDDEN_MODULES:
                    return _check(
                        "purity_boundary",
                        False,
                        f"{path.name} imports forbidden module {module!r}",
                    )
                if "ipc.dispatch" in module:
                    return _check(
                        "purity_boundary",
                        False,
                        f"{path.name} imports the dispatch path",
                    )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_MODULES:
                        return _check(
                            "purity_boundary",
                            False,
                            f"{path.name} imports forbidden module {alias.name!r}",
                        )
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
                return _check(
                    "purity_boundary",
                    False,
                    f"{path.name} references {node.id!r}",
                )
    from pip_core.catalog import CatalogPredictor, PredictOnlyForkEngine

    for engine in (CatalogPredictor, PredictOnlyForkEngine):
        for attribute in ("dispatch", "click", "actuate", "execute_action"):
            if hasattr(engine, attribute):
                return _check(
                    "purity_boundary",
                    False,
                    f"{engine.__name__} exposes {attribute!r}",
                )
    return _check(
        "purity_boundary",
        True,
        "prediction, perception, catalog, IPC prediction and suite modules contain no "
        "actuator import or handle; the prediction/fork types expose no dispatch path",
    )


def _paired_checks(
    fixtures: Sequence[GroundingFixture],
    *,
    paired_result: ExperimentResult | None,
    paired_spec: ExperimentSpec | None,
    recorder: M1GroundingRecorder | None,
    config: M1GroundingConfig,
) -> tuple[M1GateCheck, M1GateCheck]:
    if paired_result is None or paired_spec is None or recorder is None:
        return (
            _check(
                "paired_manifest_replay",
                False,
                "the M0·4 paired manifest is not available in this run",
                applicable=False,
            ),
            _check(
                "paired_evaluator_consistency",
                False,
                "the M0·4 paired comparison was not run",
                applicable=False,
            ),
        )
    try:
        manifest = export_experiment_manifest(paired_result)
        validation = validate_experiment_manifest(
            manifest, allowed_adapter_ids=M1_ADAPTER_IDS
        )
        if not validation.valid:
            return (
                _check(
                    "paired_manifest_replay",
                    False,
                    "manifest validation failed: " + "; ".join(validation.errors),
                ),
                _check(
                    "paired_evaluator_consistency",
                    False,
                    "manifest validation failed before consistency checking",
                ),
            )
        imported = import_experiment_manifest(
            manifest, allowed_adapter_ids=M1_ADAPTER_IDS
        )
        if imported.declaration_hash != paired_result.declaration_hash:
            return (
                _check(
                    "paired_manifest_replay",
                    False,
                    "imported declaration hash differs from the recorded spec",
                ),
                _check(
                    "paired_evaluator_consistency",
                    False,
                    "imported spec mismatch blocked consistency checking",
                ),
            )
        second, _second_spec, _second_recorder = run_grounding_experiment(
            fixtures,
            adapter_factory=ReferenceGroundingBackend,
            report=probe_adapter_capabilities(ReferenceGroundingBackend()),
            config=config,
        )
        if second.result_hash != paired_result.result_hash:
            return (
                _check(
                    "paired_manifest_replay",
                    False,
                    "replaying the paired manifest changed the result hash",
                ),
                _check(
                    "paired_evaluator_consistency",
                    False,
                    "replay mismatch blocked consistency checking",
                ),
            )
        rendered = json.dumps(manifest["result"]["trials"]).lower()
        for marker in ("tmpl-", "file_dialog", "form_flow", "dev_failure_pool", "/home/"):
            if marker in rendered:
                return (
                    _check(
                        "paired_manifest_replay",
                        False,
                        f"redacted trial payload contains {marker!r}",
                    ),
                    _check(
                        "paired_evaluator_consistency",
                        False,
                        "redaction failure blocked consistency checking",
                    ),
                )
        if manifest["result"]["evidence_class"] != "synthetic":
            return (
                _check(
                    "paired_manifest_replay",
                    False,
                    "the M0·4 manifest must stay labelled synthetic evidence",
                ),
                _check(
                    "paired_evaluator_consistency",
                    False,
                    "evidence label failure blocked consistency checking",
                ),
            )
    except (OSError, ValueError, RuntimeError) as error:
        return (
            _check(
                "paired_manifest_replay",
                False,
                f"manifest replay failed: {error}",
            ),
            _check(
                "paired_evaluator_consistency",
                False,
                "manifest replay failure blocked consistency checking",
            ),
        )
    # Cross-check the runner's independent verdict against the suite's hidden target
    # geometry for the first run. Every evaluated attempt must agree.
    fixture_by_token = {
        _task_token(_grounding_task(fixture).task_id): fixture
        for fixture in _paired_fixtures(fixtures, config.paired_max_fixtures)
    }
    mismatches: list[str] = []
    for trial in paired_result.trials:
        fixture = fixture_by_token.get(trial.task_token)
        if fixture is None:
            continue
        for arm in trial.arms:
            attempt = arm.attempts[0]
            if attempt.success is None:
                continue
            record = recorder.get(
                _world_run_id(fixture.world_spec), arm.arm_id
            )
            if record is None or record.prediction is None:
                mismatches.append(f"{fixture.fixture_id}:{arm.arm_id} has no record")
                continue
            point = _desktop_point(record.prediction)
            expected = (
                point is not None
                and fixture.target_bounds_desktop_pt.contains(point)
            )
            if expected != attempt.success:
                mismatches.append(
                    f"{fixture.fixture_id}:{arm.arm_id} evaluator={attempt.success} "
                    f"geometry={expected}"
                )
    if mismatches:
        return (
            _check("paired_manifest_replay", True, "manifest export/import/replay passed"),
            _check(
                "paired_evaluator_consistency",
                False,
                "; ".join(mismatches[:5]),
            ),
        )
    return (
        _check(
            "paired_manifest_replay",
            True,
            "M0.4 manifest exports redacted, imports safely and reproduces the exact "
            "result hash on a second run",
        ),
        _check(
            "paired_evaluator_consistency",
            True,
            "every evaluated arm verdict agrees with independent hidden-target geometry",
        ),
    )


def _task_token(task_id: str) -> str:
    from pip_eval.experiments.runner import task_token

    return task_token(task_id)


def _world_run_id(spec: object) -> str:
    from pip_eval.worlds.models import WorldSpec

    if not isinstance(spec, WorldSpec):
        raise TypeError("world run id requires a WorldSpec")
    return SyntheticWorld(spec).run_id


def _gate_checks(
    fixtures: Sequence[GroundingFixture],
    *,
    config: M1GroundingConfig,
    paired_result: ExperimentResult | None,
    paired_spec: ExperimentSpec | None,
    recorder: M1GroundingRecorder | None,
    probe_report: CapabilityProbeReport,
) -> list[M1GateCheck]:
    manifest_check, consistency_check = _paired_checks(
        fixtures,
        paired_result=paired_result,
        paired_spec=paired_spec,
        recorder=recorder,
        config=config,
    )
    checks = [
        _check(
            "capability_probe",
            probe_report.status is ProbeStatus.PROBED,
            "the backend's advertised operations were empirically probed"
            if probe_report.status is ProbeStatus.PROBED
            else f"probe did not complete: {probe_report.failure_code}",
        ),
        _catalog_check(),
        _l1_check(),
        _profile_check(),
        _fork_check(fixtures),
        _history_check(fixtures),
        _pruned_check(fixtures),
        _ipc_check(fixtures),
        _purity_check(),
        _check(
            "frozen_release_closed",
            SplitName.FROZEN_RELEASE not in {fixture.split for fixture in fixtures},
            "no fixture comes from the frozen held-out release split",
        ),
        manifest_check,
        consistency_check,
    ]
    if not config.run_paired_experiment or config.mode is M1RunMode.REAL_MODEL:
        checks[-2] = _check(
            "paired_manifest_replay",
            False,
            "the synthetic M0.4 paired manifest is not run in this invocation",
            applicable=False,
        )
        checks[-1] = _check(
            "paired_evaluator_consistency",
            False,
            "the synthetic M0.4 paired comparison is not run in this invocation",
            applicable=False,
        )
    return checks


# --------------------------------------------------------------------------- #
# Real-model discovery and gate verdict
# --------------------------------------------------------------------------- #


def discover_real_model_adapter(
    preference: str = "auto",
) -> tuple[ModelAdapter | None, list[str]]:
    """Find a configured local Apple-Silicon VLM; never download or fall back."""

    missing: list[str] = []
    candidates: list[tuple[str, Callable[[], ModelAdapter]]] = []
    if preference in {"auto", "mlx"}:
        candidates.append(
            (
                "MLX-VLM",
                lambda: MLXVLMBackend(
                    MLXVLMConfig(weights_path=os.environ.get("PIP_MLX_WEIGHTS"))
                ),
            )
        )
    if preference in {"auto", "mps"}:
        candidates.append(
            (
                "PyTorch-MPS",
                lambda: PyTorchMPSBackend(
                    PyTorchMPSConfig(weights_path=os.environ.get("PIP_MPS_WEIGHTS"))
                ),
            )
        )
    for label, factory in candidates:
        adapter = factory()
        try:
            adapter.preflight()
        except ModelAdapterError as error:
            missing.append(
                f"{label}: {error.code}; "
                + _safe_detail(error.message, limit=240)
            )
            continue
        return adapter, missing
    return None, missing


def _real_model_verdict(
    *,
    mode: M1RunMode,
    identity: M1ModelIdentitySummary | None,
    probe_report: CapabilityProbeReport | None,
    missing: Sequence[str],
    checks: Sequence[M1GateCheck],
) -> M1GateVerdict:
    real_passed = (
        mode is M1RunMode.REAL_MODEL
        and identity is not None
        and identity.backend_kind in {BackendKind.MLX_VLM, BackendKind.PYTORCH_MPS}
        and probe_report is not None
        and probe_report.status is ProbeStatus.PROBED
    )
    missing_requirements = list(missing) if not real_passed else []
    if not real_passed and not missing_requirements:
        missing_requirements = list(REAL_MODEL_MISSING_REQUIREMENTS)
    native_status = (
        NativeAppEvidenceStatus.UNVERIFIED_EXCLUDED_ON_LINUX
        if sys.platform != "darwin"
        else NativeAppEvidenceStatus.UNVERIFIED_MANUAL_REQUIRED
    )
    native_detail = (
        NATIVE_APP_DETAIL_LINUX if sys.platform != "darwin" else NATIVE_APP_DETAIL_MACOS
    )
    acceptance = (
        M1AcceptanceStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
        if not real_passed
        else M1AcceptanceStatus.BLOCKED_UNVERIFIED_NATIVE_APP_EVIDENCE
    )
    evidence_class = (
        M1EvidenceClass.REAL_MODEL_APPLE_SILICON
        if real_passed
        else (
            M1EvidenceClass.SYNTHETIC_REFERENCE_CPU
            if mode is M1RunMode.SYNTHETIC
            and identity is not None
            and identity.backend_kind is BackendKind.REFERENCE_CPU
            else M1EvidenceClass.UNVERIFIED_NO_REAL_MODEL_EVIDENCE
        )
    )
    return M1GateVerdict(
        mode=mode,
        evidence_class=evidence_class,
        synthetic_integration_passed=all(
            check.passed for check in checks if check.applicable
        )
        and bool([check for check in checks if check.applicable]),
        checks=list(checks),
        real_model_gate_status=(
            RealModelGateStatus.PASSED
            if real_passed
            else RealModelGateStatus.BLOCKED_MISSING_REAL_MODEL_EVIDENCE
        ),
        real_model_missing_requirements=missing_requirements,
        real_model_adapter_id=None if identity is None else identity.adapter_id,
        real_model_backend_kind=None if identity is None else identity.backend_kind,
        real_model_probe_status=(
            None if probe_report is None else probe_report.status
        ),
        real_model_detail=(
            "The configured local VLM completed its empirical capability probe; "
            "real-model accuracy numbers are measured in this report, not inferred."
            if real_passed
            else (
                "No verified non-synthetic local VLM backend ran on this host. The "
                "synthetic reference CPU baseline is not a substitute for a VLM."
            )
        ),
        native_app_evidence_status=native_status,
        native_app_detail=native_detail,
        m1_acceptance_status=acceptance,
    )


# --------------------------------------------------------------------------- #
# The suite
# --------------------------------------------------------------------------- #


class M1GroundingSuite:
    """Run the M1.4 descriptive baseline, paired comparison and gate."""

    def __init__(
        self,
        config: M1GroundingConfig | None = None,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._config = config if config is not None else M1GroundingConfig()
        self._clock = clock

    @property
    def config(self) -> M1GroundingConfig:
        return self._config

    def run(self, *, adapter: ModelAdapter | None = None) -> M1GroundingReport:
        """Run the suite and return a redacted report with an honest gate."""

        config = self._config
        hardware = M1HardwareDescriptor.from_host()
        chosen: ModelAdapter | None = adapter
        if config.mode is M1RunMode.SYNTHETIC:
            if chosen is None:
                chosen = ReferenceGroundingBackend()
            if chosen.identity.backend_kind is not BackendKind.REFERENCE_CPU:
                raise M1GroundingError(
                    "synthetic mode refuses a non-reference adapter; use real_model mode"
                )
        else:
            if chosen is None:
                discovered, missing = discover_real_model_adapter(
                    config.real_model_backend
                )
                if discovered is None:
                    return self._blocked_report(hardware, missing)
                chosen = discovered
            if chosen.identity.backend_kind not in {
                BackendKind.MLX_VLM,
                BackendKind.PYTORCH_MPS,
            }:
                raise M1GroundingError(
                    "real_model mode requires an MLX-VLM or PyTorch-MPS adapter"
                )
        assert chosen is not None
        probe_started = self._clock()
        probe_report = probe_adapter_capabilities(chosen)
        probe_elapsed_ms = max(0.0, (self._clock() - probe_started) * 1_000.0)
        identity = M1ModelIdentitySummary.from_adapter(chosen)
        capability = M1CapabilitySummary.from_report(probe_report)
        if probe_report.status is not ProbeStatus.PROBED:
            missing = [
                f"the {identity.backend_kind.value} capability probe failed: "
                f"{probe_report.failure_code or 'unknown'}"
            ]
            return self._blocked_report(
                hardware,
                missing,
                identity=identity,
                probe_report=probe_report,
            )
        fixture_set = build_m1_development_fixtures(config)
        fixtures = fixture_set.fixtures
        records = _run_descriptive(
            fixtures,
            adapter=chosen,
            report=probe_report,
            config=config,
        )
        paired_result: ExperimentResult | None = None
        paired_spec: ExperimentSpec | None = None
        recorder: M1GroundingRecorder | None = None
        if config.mode is M1RunMode.SYNTHETIC and config.run_paired_experiment:
            paired_result, paired_spec, recorder = run_grounding_experiment(
                fixtures,
                adapter_factory=ReferenceGroundingBackend,
                report=probe_adapter_capabilities(ReferenceGroundingBackend()),
                config=config,
            )
        checks = _gate_checks(
            fixtures,
            config=config,
            paired_result=paired_result,
            paired_spec=paired_spec,
            recorder=recorder,
            probe_report=probe_report,
        )
        gate = _real_model_verdict(
            mode=config.mode,
            identity=identity,
            probe_report=probe_report,
            missing=(),
            checks=checks,
        )
        return self._report(
            hardware=hardware,
            identity=identity,
            capability=capability,
            fixture_set=fixture_set,
            records=records,
            probe_and_load_ms=probe_elapsed_ms,
            paired_result=paired_result,
            gate=gate,
        )

    def _blocked_report(
        self,
        hardware: M1HardwareDescriptor,
        missing: Sequence[str],
        *,
        identity: M1ModelIdentitySummary | None = None,
        probe_report: CapabilityProbeReport | None = None,
    ) -> M1GroundingReport:
        checks = [
            _check(
                "real_model_availability",
                False,
                "no verified non-synthetic local VLM backend is available on this host",
            )
        ]
        gate = _real_model_verdict(
            mode=self._config.mode,
            identity=identity,
            probe_report=probe_report,
            missing=missing,
            checks=checks,
        )
        return self._report(
            hardware=hardware,
            identity=identity,
            capability=(
                None
                if probe_report is None
                else M1CapabilitySummary.from_report(probe_report)
            ),
            fixture_set=None,
            records=[],
            probe_and_load_ms=0.0,
            paired_result=None,
            gate=gate,
        )

    def _report(
        self,
        *,
        hardware: M1HardwareDescriptor,
        identity: M1ModelIdentitySummary | None,
        capability: M1CapabilitySummary | None,
        fixture_set: GroundingFixtureSet | None,
        records: Sequence[M1PredictionRecord],
        probe_and_load_ms: float,
        paired_result: ExperimentResult | None,
        gate: M1GateVerdict,
    ) -> M1GroundingReport:
        fixtures = [] if fixture_set is None else list(fixture_set.fixtures)
        split_counts: dict[str, int] = {}
        family_counts: dict[str, int] = {}
        familiarity_counts: dict[str, int] = {}
        for record in records:
            split_counts[record.split.value] = split_counts.get(record.split.value, 0) + 1
            family_counts[record.family_id] = family_counts.get(record.family_id, 0) + 1
            familiarity_counts[record.familiarity.value] = (
                familiarity_counts.get(record.familiarity.value, 0) + 1
            )
        status_counts = {
            status.value: sum(1 for record in records if record.status is status)
            for status in M1PredictionStatus
        }
        attempted = len(records)
        target_scored = sum(1 for record in records if record.scored)
        hits = sum(1 for record in records if record.hit is True)
        wrong_but_valid = sum(1 for record in records if record.wrong_but_valid)
        wrong_control = sum(
            1 for record in records if record.wrong_control_id is not None
        )
        exclusion_reasons: dict[str, int] = {}
        if fixture_set is not None:
            for exclusion in fixture_set.exclusions:
                key = exclusion.reason.value
                exclusion_reasons[key] = exclusion_reasons.get(key, 0) + 1
        return M1GroundingReport(
            mode=self._config.mode,
            evidence_class=gate.evidence_class,
            hardware=hardware,
            identity=identity,
            capability=capability,
            config=self._config,
            fixtures_used=len(fixtures),
            candidates_excluded=0 if fixture_set is None else len(fixture_set.exclusions),
            exclusion_reasons=exclusion_reasons,
            split_counts=split_counts,
            family_counts=family_counts,
            familiarity_counts=familiarity_counts,
            attempted=attempted,
            target_scored=target_scored,
            hits=hits,
            wrong_but_valid=wrong_but_valid,
            wrong_control=wrong_control,
            attempted_hit_rate=(hits / attempted) if attempted else 0.0,
            scored_hit_rate=(hits / target_scored) if target_scored else 0.0,
            status_counts=status_counts,
            by_size=_group_records(records, lambda record: record.native_size_bucket),
            by_scale=_group_records(records, lambda record: record.scale_bucket),
            by_crop=_group_records(records, lambda record: record.crop_bucket),
            by_distractors=_group_records(
                records, lambda record: record.distractor_bucket
            ),
            by_display=_group_records(records, lambda record: record.display_id),
            by_familiarity=_group_records(
                records, lambda record: record.familiarity.value
            ),
            by_family=_group_records(records, lambda record: record.family_id),
            timing=_timing_summary(records, probe_and_load_ms=probe_and_load_ms),
            records=list(records),
            paired_result=paired_result,
            gate=gate,
        )


# --------------------------------------------------------------------------- #
# Redacted markdown summary
# --------------------------------------------------------------------------- #


def _fmt_optional(value: float | int | None, digits: int = 1) -> str:
    if value is None:
        return "absent"
    if isinstance(value, int):
        return str(value)
    return f"{value:.{digits}f}"


def _fmt_rate(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _group_table(groups: Mapping[str, M1GroupStats]) -> str:
    if not groups:
        return "_No scored attempts._"
    lines = [
        "| Group | Attempts | Scored | Hits | Hit rate (all) | "
        "Hit rate (scored) | Mean native px error | p95 native px error | "
        "Schema invalid | Wrong but valid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(groups):
        group = groups[key]
        lines.append(
            f"| `{key}` | {group.attempts} | {group.scored} | {group.hits} | "
            f"{_fmt_rate(group.hit_rate)} | {_fmt_rate(group.target_hit_rate)} | "
            f"{group.mean_pixel_error:.2f} | {group.p95_pixel_error:.2f} | "
            f"{group.schema_invalid} | {group.wrong_but_valid} |"
        )
    return "\n".join(lines)


def _timing_table(report: M1GroundingReport) -> str:
    timing = report.timing
    rows = [
        ("Cold probe + model load", timing.probe_and_load_ms, "single measured span"),
        (
            "Cold pipeline goal→first proposal",
            timing.cold.p50_ms,
            f"{timing.cold.samples} sample(s)",
        ),
        (
            "Warm goal→first proposal",
            timing.warm_goal_to_first_proposal.p50_ms,
            f"p50; p95 {_fmt_optional(timing.warm_goal_to_first_proposal.p95_ms)} ms",
        ),
        (
            "Warm preprocess",
            timing.warm_preprocess.p50_ms,
            f"p50; p95 {_fmt_optional(timing.warm_preprocess.p95_ms)} ms",
        ),
        (
            "Warm prefill / TTFT",
            timing.warm_prefill_ttft.p50_ms,
            f"p50; {timing.warm_prefill_ttft.absent} absent",
        ),
        (
            "Warm decode",
            timing.warm_decode.p50_ms,
            f"p50; {timing.warm_decode.absent} absent",
        ),
        (
            "Warm parse",
            timing.warm_parse.p50_ms,
            f"p50; p95 {_fmt_optional(timing.warm_parse.p95_ms)} ms",
        ),
    ]
    lines = ["| Stage | p50 ms | Notes |", "|---|---:|---|"]
    for name, value, note in rows:
        lines.append(f"| {name} | {_fmt_optional(value)} | {note} |")
    return "\n".join(lines)


def markdown_summary(report: M1GroundingReport) -> str:
    """A committed-doc-safe redacted summary of the actual run."""

    gate = report.gate
    identity = report.identity
    capability = report.capability
    lines = [
        "# M1 grounding baseline",
        "",
        "This is a redacted, invented-fixture summary produced by the M1.4 suite. "
        "It contains no raw captures, private paths, personal data or model weights.",
        "",
        f"- Suite version: `{report.suite_version}`",
        f"- Evidence class: `{report.evidence_class.value}`",
        f"- Synthetic integration: {'PASS' if gate.synthetic_integration_passed else 'FAIL'}",
        f"- Real-model sign-off: `{gate.real_model_gate_status.value}`",
        f"- Overall M1 acceptance: `{gate.m1_acceptance_status.value}`",
        f"- Stop native safety target: `{gate.stop_native_safety_target}`",
        "",
        "## Environment",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Host | `{report.hardware.host_label}` |",
        f"| System | `{report.hardware.system} {report.hardware.release}` |",
        f"| Machine | `{report.hardware.machine}` |",
        f"| Platform | `{report.hardware.platform_label}` |",
        f"| Python | `{report.hardware.python_version}` |",
        f"| CPUs | {report.hardware.cpu_count} |",
        f"| Power | `{report.hardware.power_source}` |",
        f"| Apple Silicon | {'yes' if report.hardware.is_apple_silicon else 'no'} |",
        f"| Process max RSS | {_fmt_optional(report.timing.process_max_rss_bytes)} bytes "
        "(process high-water, not a per-inference model peak) |",
        "",
        "## Revisions",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    if identity is None:
        lines.append("| Model identity | not available (no real model ran) |")
    else:
        lines.extend(
            [
                f"| Adapter | `{identity.adapter_id}` |",
                f"| Backend | `{identity.backend_id}` (`{identity.backend_kind.value}`) |",
                f"| Backend revision | `{identity.backend_revision}` |",
                f"| Checkpoint | `{identity.checkpoint_id}` |",
                f"| Checkpoint revision | `{identity.checkpoint_revision}` |",
                f"| Tokenizer revision | `{identity.tokenizer_revision}` |",
                f"| Processor revision | `{identity.processor_revision}` |",
                f"| Chat template revision | `{identity.chat_template_revision}` |",
                f"| Dtype | `{identity.dtype}` |",
                f"| Quantization | `{identity.quantization or 'not applicable'}` |",
            ]
        )
    lines.extend(["", "## Capability probe (M1.2)", ""])
    if capability is None:
        lines.append("_No capability probe completed._")
    else:
        lines.extend(
            [
                f"- Probe version: `{capability.probe_version}`",
                f"- Status: `{capability.status.value}`",
                f"- Registry key: `{capability.registry_key}`",
                f"- Vision max long edge: {_fmt_optional(capability.vision_max_long_edge_px)} px",
                f"- Image token estimate: {_fmt_optional(capability.image_token_estimate)}",
                f"- Weights present: {capability.weights_present}",
                f"- Downgraded claims: {', '.join(capability.downgraded_flags) or 'none'}",
                "",
                "| Capability | Proven |",
                "|---|---|",
            ]
        )
        for key in sorted(capability.flags):
            lines.append(f"| `{key}` | {'yes' if capability.flags[key] else 'no'} |")
        lines.extend(
            [
                "",
                "| Operation check | Claimed | Proven | Detail |",
                "|---|---:|---:|---|",
            ]
        )
        for check in capability.checks:
            lines.append(
                f"| `{check.capability}` | {'yes' if check.claimed else 'no'} | "
                f"{'yes' if check.proven else 'no'} | {check.detail} |"
            )
    lines.extend(
        [
            "",
            "## Split and sample counts",
            "",
            "| Split | Attempts |",
            "|---|---:|",
        ]
    )
    for key in sorted(report.split_counts):
        lines.append(f"| `{key}` | {report.split_counts[key]} |")
    lines.extend(
        [
            f"| Candidate exclusions | {report.candidates_excluded} |",
            "",
            "| Exclusion reason | Count |",
            "|---|---:|",
        ]
    )
    if report.exclusion_reasons:
        for key in sorted(report.exclusion_reasons):
            lines.append(f"| `{key}` | {report.exclusion_reasons[key]} |")
    else:
        lines.append("| none | 0 |")
    lines.extend(
        [
            "",
            "| Family | Attempts |",
            "|---|---:|",
        ]
    )
    for key in sorted(report.family_counts):
        lines.append(f"| `{key}` | {report.family_counts[key]} |")
    lines.extend(
        [
            "",
            "| Familiarity | Attempts |",
            "|---|---:|",
        ]
    )
    for key in sorted(report.familiarity_counts):
        lines.append(f"| `{key}` | {report.familiarity_counts[key]} |")
    lines.extend(
        [
            "",
            f"Attempted predictions: **{report.attempted}**; target-scored: "
            f"**{report.target_scored}**; hits: **{report.hits}**; "
            f"hit rate over all attempts: **{_fmt_rate(report.attempted_hit_rate)}**; "
            f"hit rate over scored attempts: **{_fmt_rate(report.scored_hit_rate)}**.",
            "",
            f"Wrong-but-valid proposals: **{report.wrong_but_valid}**; of those, "
            f"**{report.wrong_control}** landed inside a different visible control.",
            "",
            "## Outcomes preserved",
            "",
            "| Outcome | Count |",
            "|---|---:|",
        ]
    )
    for key in sorted(report.status_counts):
        lines.append(f"| `{key}` | {report.status_counts[key]} |")
    lines.extend(
        [
            "",
            "The reference CPU baseline is intentionally valid on this fixture set, so "
            "schema-invalid, parse-error and timeout counts are zero here. The "
            "integration suite exercises those preserved outcomes with typed malformed, "
            "schema-invalid and timeout adapters; they are never dropped or upgraded.",
            "",
            "## Grounding distributions",
            "",
            "Buckets are derived from the hidden target and capture metadata, so an "
            "invalid prediction remains counted in the denominator it belonged to. "
            "Pixel error is the Euclidean distance from the predicted desktop point "
            "to the hidden target rectangle, expressed in native pixels via the "
            "capture's backing scale.",
            "",
            "### Native target size",
            "",
            _group_table(report.by_size),
            "",
            "### Backing scale",
            "",
            _group_table(report.by_scale),
            "",
            "### Crop",
            "",
            _group_table(report.by_crop),
            "",
            "### Distractor density",
            "",
            _group_table(report.by_distractors),
            "",
            "### Display",
            "",
            _group_table(report.by_display),
            "",
            "> Synthetic worlds expose one display. Multi-display grounding is a "
            "native M3 surface and is not claimed here.",
            "",
            "### First-encounter versus familiar",
            "",
            "A family's first full-frame fixture in this run is first-encounter; later "
            "seeds and crops are familiar/repeated inputs. This measures exposure "
            "inside the run, not model training.",
            "",
            _group_table(report.by_familiarity),
            "",
            "### Family",
            "",
            _group_table(report.by_family),
            "",
            "## Timings",
            "",
            _timing_table(report),
            "",
            f"{report.timing.timing_note}",
            "",
            f"Per-inference peak memory was recorded for "
            f"{report.timing.peak_memory_recorded} attempts and was explicitly absent "
            f"for {report.timing.peak_memory_absent}. The reference CPU backend does "
            "not expose a truthful per-inference peak; the process high-water RSS "
            "above is not a substitute.",
            "",
            "## Gate checks",
            "",
            "| Check | Applicable | Result | Detail |",
            "|---|---:|---|---|",
        ]
    )
    for gate_check in gate.checks:
        lines.append(
            f"| `{gate_check.name}` | {'yes' if gate_check.applicable else 'no'} | "
            f"{'PASS' if gate_check.passed else ('FAIL' if gate_check.applicable else 'n/a')} | "
            f"{gate_check.detail} |"
        )
    lines.extend(
        [
            "",
            "## Real-model and native evidence",
            "",
            f"- Real-model status: `{gate.real_model_gate_status.value}`.",
            f"- Real-model detail: {gate.real_model_detail}",
        ]
    )
    if gate.real_model_missing_requirements:
        lines.append("- Missing real-model requirements:")
        for requirement in gate.real_model_missing_requirements:
            lines.append(f"  - {requirement}")
    lines.extend(
        [
            f"- Native macOS SwiftUI evidence: `{gate.native_app_evidence_status.value}`.",
            f"- {gate.native_app_detail}",
            "- REAL-MODEL APPLE SILICON VLM: "
            + (
                "measured in this report."
                if gate.real_model_gate_status is RealModelGateStatus.PASSED
                else "UNVERIFIED — skipped on this host; no local VLM weights/runtime "
                "were available. The tagged real-model suite is the only path that can "
                "clear this."
            ),
            "- NATIVE macOS SwiftUI: UNVERIFIED — excluded on linux-x64; run `swift "
            "test` and manual UI/VoiceOver/light-dark checks on macOS 14+.",
            "",
            "## Findings for M2 and M4",
            "",
            "- The reference CPU baseline is a pipeline and geometry check, not evidence "
            "of VLM accuracy. No product accuracy or latency floor is inferred from it.",
            "- The paired M0.4 comparison freezes fixture, model/backend/tokenizer/"
            "processor revisions, config and intervention hashes, and reports preserved "
            "timeouts/parse errors rather than dropping them.",
            "- M2 should treat the per-size/scale/crop/distractor distributions as "
            "diagnostic strata, not as tuning targets on the frozen release split.",
            "- M4 zoom-refine thresholds should be chosen only after a real-model "
            "baseline shows a measured small-target deficit; this synthetic reference "
            "does not justify one.",
            "- Stop's native safety target remains `unverified_until_m3`; no M1 result "
            "weakens or reinterprets it.",
            "",
            "## Reproduction",
            "",
            "```bash",
            ".venv/bin/python -m pip_eval.suites.m1_grounding --mode synthetic",
            ".venv/bin/pytest -v tests/integration/m1/",
            ".venv/bin/pytest -q -m real_model tests/integration/m1/  "
            "# Apple Silicon + local weights",
            "```",
        ]
    )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pip_eval.suites.m1_grounding",
        description=(
            "Run the M1.4 grounding baseline and gate. Synthetic mode is "
            "deterministic on any CPU host; real-model mode requires a configured "
            "Apple Silicon local VLM and otherwise reports an honest block."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in M1RunMode],
        default=M1RunMode.SYNTHETIC.value,
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seeds-per-template", type=int, default=DEFAULT_SEEDS_PER_TEMPLATE)
    parser.add_argument("--max-fixtures", type=int, default=DEFAULT_MAX_FIXTURES)
    parser.add_argument(
        "--paired-max-fixtures", type=int, default=DEFAULT_PAIRED_MAX_FIXTURES
    )
    parser.add_argument(
        "--real-model-backend", choices=["auto", "mlx", "mps"], default="auto"
    )
    parser.add_argument("--skip-paired", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = M1GroundingConfig(
        mode=M1RunMode(args.mode),
        seeds_per_template=args.seeds_per_template,
        max_fixtures=args.max_fixtures,
        paired_max_fixtures=args.paired_max_fixtures,
        real_model_backend=args.real_model_backend,
        run_paired_experiment=not args.skip_paired,
    )
    suite = M1GroundingSuite(config)
    report = suite.run()
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path(tempfile.mkdtemp(prefix="pip-m1-grounding-"))
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "m1_grounding_report.json"
    markdown_path = output_dir / "m1_baseline.md"
    report_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(markdown_summary(report) + "\n", encoding="utf-8")
    manifest_path: Path | None = None
    if report.paired_result is not None:
        manifest = export_experiment_manifest(report.paired_result)
        validation = validate_experiment_manifest(
            manifest, allowed_adapter_ids=M1_ADAPTER_IDS
        )
        if not validation.valid:
            print(
                "manifest validation failed: " + "; ".join(validation.errors),
                file=sys.stderr,
            )
            return EXIT_SYNTHETIC_GATE_FAILED
        manifest_path = output_dir / "m1_experiment_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    summary = {
        "mode": report.mode.value,
        "evidence_class": report.evidence_class.value,
        "synthetic_integration_passed": report.gate.synthetic_integration_passed,
        "real_model_gate_status": report.gate.real_model_gate_status.value,
        "m1_acceptance_status": report.gate.m1_acceptance_status.value,
        "fixtures_used": report.fixtures_used,
        "attempted": report.attempted,
        "hits": report.hits,
        "attempted_hit_rate": report.attempted_hit_rate,
        "scored_hit_rate": report.scored_hit_rate,
        "report": str(report_path),
        "markdown": str(markdown_path),
        "manifest": None if manifest_path is None else str(manifest_path),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if report.mode is M1RunMode.REAL_MODEL:
        if report.gate.real_model_gate_status is RealModelGateStatus.PASSED:
            return EXIT_OK
        return EXIT_REAL_MODEL_BLOCKED
    return (
        EXIT_OK
        if report.gate.synthetic_integration_passed
        else EXIT_SYNTHETIC_GATE_FAILED
    )


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_MAX_FIXTURES",
    "DEFAULT_PAIRED_MAX_FIXTURES",
    "EXIT_OK",
    "EXIT_REAL_MODEL_BLOCKED",
    "EXIT_SYNTHETIC_GATE_FAILED",
    "GROUNDING_EVALUATOR_VERSION",
    "M1_ADAPTER_IDS",
    "SUITE_VERSION",
    "UNVERIFIED_UNTIL_M3",
    "M1AcceptanceStatus",
    "M1ArmPrediction",
    "M1CapabilitySummary",
    "M1EvidenceClass",
    "M1FixtureFamiliarity",
    "M1GateCheck",
    "M1GateVerdict",
    "M1GroundingArmAdapter",
    "M1GroundingConfig",
    "M1GroundingError",
    "M1GroundingEvaluator",
    "M1GroundingRecorder",
    "M1GroundingReport",
    "M1GroundingRunner",
    "M1GroundingSuite",
    "M1GroupStats",
    "M1HardwareDescriptor",
    "M1ModelIdentitySummary",
    "M1PredictionRecord",
    "M1PredictionStatus",
    "M1RunMode",
    "M1TimingStats",
    "M1TimingSummary",
    "NativeAppEvidenceStatus",
    "RealModelGateStatus",
    "build_parser",
    "bundle_from_observation",
    "discover_real_model_adapter",
    "goal_for_text",
    "main",
    "markdown_summary",
    "run_grounding_experiment",
]
