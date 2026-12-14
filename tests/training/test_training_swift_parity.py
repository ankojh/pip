"""Static Swift parity/accessibility checks for the M8·1 L4 Training Lab views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate the
owned source files, public view contracts, VoiceOver identifiers/labels, split
firewall status, telemetry fields, checkpoint metadata, QLoRA disabled reason,
held-out-validation vs M9-gate promotion boundary, one-click rollback, forbidden
native tokens and strict M8·1 path ownership (DPO/GRPO left for M8·2/M8·3).
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_ROOT = (
    REPO_ROOT
    / "app"
    / "PipApp"
    / "L4Workbenches"
    / "LLMWorkbench"
    / "TrainingLab"
)
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)
PY_TRAINING = REPO_ROOT / "engine" / "pip_workbenches" / "training"

REQUIRED_FILES = {
    "TrainingLabView.swift": "TrainingLabView",
    "DatasetCurationView.swift": "DatasetCurationView",
    "TrainingTelemetryView.swift": "TrainingTelemetryView",
    "CheckpointLineageView.swift": "CheckpointLineageView",
    "PromotionRollbackView.swift": "PromotionRollbackView",
}

ROOT_IDENTIFIERS = {
    "TrainingLabView.swift": "training.lab.root",
    "DatasetCurationView.swift": "training.datasets.root",
    "TrainingTelemetryView.swift": "training.telemetry.root",
    "CheckpointLineageView.swift": "training.checkpoints.root",
    "PromotionRollbackView.swift": "training.promotion.root",
}

ALLOWED_TOP_LEVEL_NAMES = {
    "TrainingDisplay",
    "TrainingLabRegistration",
    "TrainingLabSection",
    "TrainingLabView",
    "TrainingDatasetKind",
    "TrainingSplitFirewallStatus",
    "TrainingDatasetCurationItem",
    "TrainingQLoRAGateNotice",
    "DatasetCurationView",
    "TrainingTelemetryPointSnapshot",
    "TrainingBudgetStatus",
    "TrainingTelemetryView",
    "TrainingBaseImmutableBadge",
    "TrainingCheckpointLineageItem",
    "CheckpointLineageView",
    "TrainingHeldOutValidationReport",
    "TrainingProfilePointerSnapshot",
    "TrainingPromotionBoundaryNotice",
    "PromotionRollbackView",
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
    "L4WorkbenchRegistry",
)


def _source(name: str) -> str:
    path = TRAINING_ROOT / name
    assert path.is_file(), f"missing M8·1 Training Lab Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def test_required_training_views_exist_and_are_public_self_contained() -> None:
    assert TRAINING_ROOT.is_dir()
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
            "struct WeightsWorkbenchView",
        ):
            assert reserved not in source
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "TrainingLabView" not in registry
    assert "training" not in registry.lower()
    combined = "\n".join(_all_sources().values())
    assert "try registry.register(.llm)" not in combined
    assert "L4WorkbenchRegistry" not in combined


def test_owned_directories_leave_dpo_and_grpo_for_m8_2_and_m8_3() -> None:
    assert not (PY_TRAINING / "methods").exists()
    assert not (PY_TRAINING / "methods" / "dpo").exists()
    assert not (PY_TRAINING / "methods" / "grpo").exists()
    assert not (TRAINING_ROOT / "DPO").exists()
    assert not (TRAINING_ROOT / "GRPO").exists()
    swift_files = {path.name for path in TRAINING_ROOT.rglob("*.swift")}
    assert swift_files == set(REQUIRED_FILES)


def test_no_forbidden_actuation_capture_or_native_import_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "PipActuator" not in source
        assert "ScreenCapture" not in source
        assert "String(format:" not in source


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


def test_root_view_surfaces_training_registration_and_all_panels() -> None:
    root = _source("TrainingLabView.swift")
    for token in (
        'owningTicket = "M8·1"',
        'disclosureLevel = "L4"',
        'registrationID = "training"',
        'apiVersion = "m8.1.training.v1"',
        "baseWeightsImmutable = true",
        "quantizedBackwardEnabled = false",
        "heldOutValidationGrantsPromotion = false",
        'promotionService = "m5.3.AtomicProfilePointerService"',
        "training.lab.root",
        "TrainingBaseImmutableBadge(",
        "DatasetCurationView(",
        "TrainingTelemetryView(",
        "CheckpointLineageView(",
        "PromotionRollbackView(",
        "Read-only base",
        "training.lab.isolation-badge",
        "training.lab.isolation-banner",
    ):
        assert token in root, f"TrainingLabView missing {token}"


def test_dataset_curation_view_surfaces_firewall_redaction_and_qlora_gate() -> None:
    datasets = _source("DatasetCurationView.swift")
    for token in (
        'case sft = "sft"',
        'case preferenceDPO = "preference_dpo"',
        'case verifiableRewardGRPO = "verifiable_reward_grpo"',
        "Zero-leakage firewall",
        "frozen_release",
        "Frozen held-out release",
        "exact sample content hash",
        "task_id",
        "provenance lineage hash",
        "template/task family",
        "same-template/different-seed",
        "Redaction strips secrets, PII and private paths",
        "0600",
        "0700",
        "QLoRA disabled",
        "Inference-only quantization is insufficient",
        "quantized backward",
        "training.datasets.root",
        "training.datasets.firewall-status",
        "training.datasets.qlora-gate",
        "training.datasets.redaction-note",
        "training.datasets.curate.",
    ):
        assert token in datasets, f"DatasetCurationView missing {token}"


def test_telemetry_view_surfaces_live_metrics_and_hard_caps() -> None:
    telemetry = _source("TrainingTelemetryView.swift")
    for token in (
        "TrainingTelemetryPointSnapshot",
        "loss",
        "lossLabel",
        "gradNorm",
        "grad_norm",
        "klDivergence",
        "kl_divergence",
        "learningRate",
        "memoryBytes",
        "tokensPerSec",
        "step",
        "maxSteps",
        "maxWallSeconds",
        "maxPeakMemoryBytes",
        "maxDiskBytes",
        "lossCurve",
        "training.telemetry.loss-curve",
        "training.telemetry.latest",
        "training.telemetry.budget",
        "training.telemetry.pause",
        "training.telemetry.stop",
        "training.telemetry.resume",
        'Button("Pause")',
        'Button("Stop")',
        'Button("Resume")',
    ):
        assert token in telemetry, f"TrainingTelemetryView missing {token}"


def test_checkpoint_and_promotion_views_surface_lineage_boundary_and_rollback() -> None:
    checkpoints = _source("CheckpointLineageView.swift")
    for token in (
        "training.checkpoints.root",
        "training.checkpoints.base-badge",
        "training.checkpoints.atomic-note",
        "trainableParameterNames",
        "trainable parameters",
        "lossDefinition",
        "loss definition",
        "sequenceAxes",
        "maskAxes",
        "sequence/mask axes",
        "optimizerState",
        "rngState",
        "samplerCursor",
        "codeConfigHash",
        "resumabilityLimits",
        "Atomic",
        "Read-only base",
        "lock.fill",
        "baseSHA256",
    ):
        assert token in checkpoints, f"CheckpointLineageView missing {token}"

    promotion = _source("PromotionRollbackView.swift")
    for token in (
        "training.promotion.root",
        "training.promotion.validation",
        "training.promotion.pointer",
        "training.promotion.rollback",
        "training.promotion.boundary-notice",
        "sandbox_validation",
        "does not grant live promotion",
        "M9 release gate",
        "external policy",
        "AtomicProfilePointerService",
        "grantsLivePromotion",
        "neverUsedFrozenRelease",
        "requiresM9ReleaseGate",
        "requiresExternalPolicy",
        "One-click rollback",
        "Rollback target",
        "versionLabel",
        "previousVersion",
    ):
        assert token in promotion, f"PromotionRollbackView missing {token}"
