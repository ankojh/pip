"""Static Swift parity/accessibility checks for the M7·2 L4 Weights views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate the
owned source files, public view contracts, VoiceOver identifiers/labels, base
hash badge, preflight summary, clone lineage/discard button, promotion-gate
notice, forbidden native tokens and the absence of second promotion paths.
Native SwiftUI build/tests stay unverified on this host.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_ROOT = REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "LLMWorkbench" / "Weights"
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "WeightsWorkbenchView.swift": "WeightsWorkbenchView",
    "WeightInspectorView.swift": "WeightInspectorView",
    "SurgicalEditView.swift": "SurgicalEditView",
    "LoRAAdapterManagerView.swift": "LoRAAdapterManagerView",
    "ModelMergeView.swift": "ModelMergeView",
}

ROOT_IDENTIFIERS = {
    "WeightsWorkbenchView.swift": "weights.workbench.root",
    "WeightInspectorView.swift": "weights.inspector.root",
    "SurgicalEditView.swift": "weights.surgical.root",
    "LoRAAdapterManagerView.swift": "weights.adapters.root",
    "ModelMergeView.swift": "weights.merge.root",
}

ALLOWED_TOP_LEVEL_NAMES = {
    "WeightsWorkbenchView",
    "WeightInspectorView",
    "SurgicalEditView",
    "LoRAAdapterManagerView",
    "ModelMergeView",
    "WeightsDisplay",
    "WeightsWorkbenchRegistration",
    "WeightsSection",
    "WeightsBaseArtifactSummary",
    "WeightsPreflightSummary",
    "WeightsLineageNode",
    "WeightsCloneLineageItem",
    "WeightsReadOnlyHashBadge",
    "WeightsPreflightSummaryView",
    "WeightsCloneLineageView",
    "WeightsPromotionGateNotice",
    "WeightsTensorStatsRow",
    "WeightsTensorDiffRow",
    "WeightsSurgicalEditKind",
    "WeightsSurgicalEditDraft",
    "WeightsAdapterRow",
    "WeightsAdapterBaselineDiff",
    "WeightsMergeAlgorithm",
    "WeightsMergeCompatibilityRow",
}

FORBIDDEN_TOKENS = (
    "HIDActuator",
    "CGEvent",
    "postEvent",
    "AXUIElement",
    "NSPasteboard",
    "ScreenCaptureKit",
    "CapturePipeline",
    "PipIPCClient",
    "ApprovalGrant(",
    "dispatchApproved",
    "NSApp.activate",
    "makeKeyAndOrderFront",
    "import AppKit",
    "import PipActuator",
    "import Capture",
    "import Permissions",
    "import Safety",
    "NSColor",
    "WorkbenchPluginRegistry",
)


def _source(name: str) -> str:
    path = WEIGHTS_ROOT / name
    assert path.is_file(), f"missing M7·2 Weights Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def test_required_weights_views_exist_and_are_public_self_contained() -> None:
    assert WEIGHTS_ROOT.is_dir()
    for name, view_name in REQUIRED_FILES.items():
        source = _source(name)
        assert f"public struct {view_name}: View" in source
        imports = set(
            re.findall(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)$", source, re.MULTILINE)
        )
        assert imports == {"SwiftUI"}, f"{name} imports unexpected modules: {imports}"
        declarations = re.findall(
            r"^(?:public\s+|internal\s+|private\s+|fileprivate\s+)?"
            r"(?:final\s+)?(?:struct|class|enum|protocol|typealias)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)",
            source,
            re.MULTILINE,
        )
        assert declarations, f"{name} declares no Swift types"
        unexpected = sorted(set(declarations) - ALLOWED_TOP_LEVEL_NAMES)
        assert unexpected == [], f"{name} declares unexpected top-level types: {unexpected}"
        for reserved in (
            "struct MemoryView",
            "struct CompareTabView",
            "struct AgentWorkbenchView",
            "struct L4WorkbenchRootView",
            "struct L4WorkbenchShell",
            "struct L4GroundingLabView",
        ):
            assert reserved not in source
    # No view registers or edits the shared L4 shell tab registry directly.
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "WeightsWorkbenchView" not in registry
    assert "try? register(.llm)" not in registry
    combined = "\n".join(_all_sources().values())
    assert "try registry.register(.llm)" not in combined
    assert "L4WorkbenchRegistry" not in combined


def test_no_forbidden_actuation_capture_or_native_import_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "PipActuator" not in source
        assert "ScreenCapture" not in source


def test_every_view_has_voiceover_labels_identifiers_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source, f"{name} has no accessibility identifiers"
        assert ".accessibilityLabel(" in source, f"{name} has no accessibility labels"
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "Isolated" in source or "isolated" in source
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 3


def test_base_badge_preflight_lineage_discard_and_promotion_gate_are_surfaced() -> None:
    workbench = _source("WeightsWorkbenchView.swift")
    assert 'identifier: "weights.base.badge"' in workbench
    assert "Read-only base" in workbench
    assert "lock.fill" in workbench
    assert "weights.preflight.summary" in workbench
    assert "Storage & memory preflight" in workbench
    assert "plannedPeakBytes" in workbench and "measuredPeakBytes" in workbench
    assert "plannedDiskBytes" in workbench and "measuredDiskBytes" in workbench
    assert "diskQuotaBytes" in workbench and "diskWithinQuota" in workbench
    assert "weights.lineage.list" in workbench
    assert "weights.lineage.discard." in workbench
    assert "Discard clone" in workbench
    assert "discarded" in workbench or "Discard cloned artifact" in workbench
    assert "restored base forward parity" in workbench
    assert "public let clones: [WeightsCloneLineageItem]" in workbench
    assert "WeightsCloneLineageView(clones: clones, onDiscard: onDiscard)" in workbench
    assert "weights.promotion.notice" in workbench
    assert "Promotion gate" in workbench
    assert "no automatic live-profile changes" in workbench
    assert "M5·3 AtomicProfilePointerService" in workbench
    assert 'owningTicket = "M7·2"' in workbench
    assert 'promotionService = "m5.3.AtomicProfilePointerService"' in workbench
    assert "immutableBaseRequired = true" in workbench
    assert 'disclosureLevel = "L4"' in workbench
    assert "weights.workbench.root" in workbench
    assert "WeightsReadOnlyHashBadge(" in workbench
    assert "WeightsPreflightSummaryView(summary: preflight)" in workbench
    for section in ("inspector", "surgicalEdit", "adapters", "merge"):
        assert section in workbench
    # Every other view also renders a read-only base hash badge.
    for name, identifier in (
        ("WeightInspectorView.swift", "weights.inspector.base-badge"),
        ("SurgicalEditView.swift", "weights.surgical.base-badge"),
        ("LoRAAdapterManagerView.swift", "weights.adapters.base-badge"),
        ("ModelMergeView.swift", "weights.merge.base-badge"),
    ):
        source = _source(name)
        assert identifier in source
        assert "WeightsReadOnlyHashBadge(" in source


def test_inspector_surgery_and_adapter_views_encode_their_invariants() -> None:
    inspector = _source("WeightInspectorView.swift")
    for token in (
        "l2Norm",
        "frobeniusNorm",
        "spectralNorm",
        "histogramCounts",
        "maxAbsDiff",
        "l2Difference",
        "exactEqual",
        "Read-only inspection",
        "weights.inspector.tensor.",
        "weights.inspector.diff.",
    ):
        assert token in inspector, f"WeightInspectorView missing {token}"

    surgical = _source("SurgicalEditView.swift")
    for token in (
        "svd_truncation",
        "low_rank",
        "rank1",
        "slice_scale",
        "slice_zero",
        "W' = W + alpha * u v^T",
        "W' = U[:, :r] diag(S[:r]) Vt[:r, :]",
        "W[slice] = factor * W[slice]",
        "W[slice] = 0",
        "read-only base weights are hash-verified before and after",
        "restores forward-pass parity",
        "Shape-changing or topology-mutating edits are rejected here",
        "architecture sandbox experiments belong to M7·4",
        "Apply to clone",
        "Discard clone and reset",
        "weights.surgical.topology-notice",
    ):
        assert token in surgical, f"SurgicalEditView missing {token}"

    adapters = _source("LoRAAdapterManagerView.swift")
    for token in (
        "LoRA adapters",
        "ModelSession KV/prefix caches",
        "stale cache reuse fails closed",
        "alpha/r",
        "multiplier",
        "effectiveScale",
        "Hot-swap",
        "Scale x2",
        "Detach",
        "Bake active stack",
        "Instant baseline diff",
        "baseWeightsUnchanged",
        "weights.adapters.cache-invalidation-note",
        "weights.adapters.baseline-diff",
    ):
        assert token in adapters, f"LoRAAdapterManagerView missing {token}"


def test_merge_view_pins_algorithm_revisions_and_endpoint_limits() -> None:
    merge = _source("ModelMergeView.swift")
    for token in (
        "Linear interpolation",
        "SLERP",
        "TIES-Merging",
        "DARE",
        "Task-vector add",
        "Task-vector subtract",
        "linear-interpolation-v1",
        "tensor-slerp-v1",
        "yadav2023-ties-per-tensor-v1",
        "yu2024-dare-bernoulli-rescale-v1",
        "ilharco2023-task-vector-v1",
        "alpha=0 -> A, alpha=1 -> B",
        "do not apply to",
        "usesInterpolationEndpoints",
        "requiresSeed",
        "requiresDensity",
        "requiresDropRate",
        "Interpolation endpoint assumptions",
        "Common base lineage, tensor keys/shapes, tokenizer/architecture, scaling and precision",
        "before allocation",
        "cleans partial staging outputs atomically",
        "weights.merge.alpha",
        "weights.merge.density",
        "weights.merge.drop-rate",
        "weights.merge.seed",
        "weights.merge.compat.",
        "WeightsPreflightSummaryView(summary: preflight)",
        "weights.merge.endpoint-note",
        "Merge into clone",
    ):
        assert token in merge, f"ModelMergeView missing {token}"
