"""M1·3 typed customization catalog, profile migration and predict-only forks.

Public surface, in the order a consumer meets it:

* :data:`~pip_core.catalog.controls.M1_CATALOG` — the one typed control catalog;
* :func:`~pip_core.catalog.resolution.resolve_controls` — requested vs. effective
  against an empirical M1·2 capability report;
* :class:`~pip_core.catalog.diff.CatalogDraft` — live diff and field/stage reset;
* :class:`~pip_core.catalog.profiles.ProfileStore` — versioned named profiles with
  forward-compatible migration;
* :class:`~pip_core.catalog.wiring.CatalogPredictor` — real pipeline wiring;
* :class:`~pip_core.catalog.fork.PredictOnlyForkEngine` — immutable baseline and
  predict-only forks with provable cache invalidation;
* :func:`~pip_core.catalog.export.export_catalog_json` — the Swift L3 document.

Nothing here imports an actuator, an IPC dispatch path or a native input handle.
"""

from __future__ import annotations

from pip_core.catalog.capabilities import (
    KNOWN_REQUIREMENTS,
    SAMPLING_CONTROL,
    VISION_MAX_RESOLUTION,
    RequirementOutcome,
    evaluate_requirement,
    evaluate_requirements,
)
from pip_core.catalog.controls import (
    CATALOG_VERSION,
    EXECUTION_MODE_UNAVAILABLE_CHOICES,
    L1_CONTROL_IDS,
    L3_ACTION_FOOTER,
    M1_CATALOG,
    M1_CONTROLS,
    M1_METADATA,
    M1_STAGES,
    MAX_COMMON_CONTROLS_PER_STAGE,
    PROFILE_IDS,
    ControlMetadata,
    L3FooterAction,
    StageDescriptor,
    advanced_controls,
    common_controls,
    control_for,
    controls_for_stage,
    l1_controls,
    metadata_for,
    stage_label,
    stage_order,
    validate_m1_catalog,
)
from pip_core.catalog.diff import CatalogDraft, ConfigChange, ConfigDiff, compute_diff
from pip_core.catalog.errors import (
    INSPECT_RECORDING_SUGGESTION,
    BlockedReplayError,
    CatalogError,
    ControlValueError,
    ProfileMigrationError,
    UnknownControlError,
)
from pip_core.catalog.export import (
    CATALOG_DOCUMENT_SCHEMA_VERSION,
    catalog_document,
    export_catalog_json,
)
from pip_core.catalog.fork import (
    FORK_PRESENTATION_KEYS,
    ForkBinding,
    ForkComparisonResult,
    ForkRun,
    PredictionSummary,
    PredictOnlyForkEngine,
    summarise_prediction,
)
from pip_core.catalog.frames import MAX_BUNDLE_FRAMES, FrameBundle, FrameCapture
from pip_core.catalog.hashing import (
    CACHE_KEY_FIELDS,
    canonical_hash,
    canonical_json,
    prediction_cache_key,
)
from pip_core.catalog.profiles import (
    BUILTIN_PROFILES,
    DEPRECATED_PROFILE_FIELDS,
    PROFILE_FIELD_RENAMES,
    PROFILE_SCHEMA_VERSION,
    NamedProfile,
    ProfileDefinition,
    ProfileLoadResult,
    ProfileMigrationReport,
    ProfileStore,
    builtin_profile,
    profile_values,
)
from pip_core.catalog.resolution import (
    ControlResolution,
    ControlStatus,
    ResolutionReport,
    resolve_controls,
)
from pip_core.catalog.values import (
    baseline_values,
    canonical_values,
    coerce_value,
    format_value,
    values_hash,
)
from pip_core.catalog.wiring import (
    CatalogPrediction,
    CatalogPredictor,
    HistoryAugmentingAdapter,
    WiredRuntimeConfig,
    frame_bytes_digest,
    request_digest,
    wired_config,
)

__all__ = [
    "BUILTIN_PROFILES",
    "CACHE_KEY_FIELDS",
    "CATALOG_DOCUMENT_SCHEMA_VERSION",
    "CATALOG_VERSION",
    "DEPRECATED_PROFILE_FIELDS",
    "EXECUTION_MODE_UNAVAILABLE_CHOICES",
    "FORK_PRESENTATION_KEYS",
    "INSPECT_RECORDING_SUGGESTION",
    "KNOWN_REQUIREMENTS",
    "L1_CONTROL_IDS",
    "L3_ACTION_FOOTER",
    "M1_CATALOG",
    "M1_CONTROLS",
    "M1_METADATA",
    "M1_STAGES",
    "MAX_BUNDLE_FRAMES",
    "MAX_COMMON_CONTROLS_PER_STAGE",
    "PROFILE_FIELD_RENAMES",
    "PROFILE_IDS",
    "PROFILE_SCHEMA_VERSION",
    "SAMPLING_CONTROL",
    "VISION_MAX_RESOLUTION",
    "BlockedReplayError",
    "CatalogDraft",
    "CatalogError",
    "CatalogPrediction",
    "CatalogPredictor",
    "ConfigChange",
    "ConfigDiff",
    "ControlMetadata",
    "ControlResolution",
    "ControlStatus",
    "ControlValueError",
    "ForkBinding",
    "ForkComparisonResult",
    "ForkRun",
    "FrameBundle",
    "FrameCapture",
    "HistoryAugmentingAdapter",
    "L3FooterAction",
    "NamedProfile",
    "PredictOnlyForkEngine",
    "PredictionSummary",
    "ProfileDefinition",
    "ProfileLoadResult",
    "ProfileMigrationError",
    "ProfileMigrationReport",
    "ProfileStore",
    "RequirementOutcome",
    "ResolutionReport",
    "StageDescriptor",
    "UnknownControlError",
    "WiredRuntimeConfig",
    "advanced_controls",
    "baseline_values",
    "builtin_profile",
    "canonical_hash",
    "canonical_json",
    "canonical_values",
    "catalog_document",
    "coerce_value",
    "common_controls",
    "compute_diff",
    "control_for",
    "controls_for_stage",
    "evaluate_requirement",
    "evaluate_requirements",
    "export_catalog_json",
    "format_value",
    "frame_bytes_digest",
    "l1_controls",
    "metadata_for",
    "prediction_cache_key",
    "profile_values",
    "request_digest",
    "resolve_controls",
    "stage_label",
    "stage_order",
    "summarise_prediction",
    "validate_m1_catalog",
    "values_hash",
    "wired_config",
]
