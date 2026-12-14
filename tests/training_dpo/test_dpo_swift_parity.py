"""Static Swift parity/accessibility checks for the M8·2 L4 DPO views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate the
owned source files, public view contracts, VoiceOver identifiers/labels,
presence of the named DPO equation and axes, explicit beta-not-measured-KL
notice, frozen reference badge, honest KL estimator/absent-reason display,
held-out promotion boundary, pair mask/firewall copy, forbidden native tokens
and strict M8·2 path ownership.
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
DPO_ROOT = TRAINING_ROOT / "DPO"

REQUIRED_FILES = {
    "DPOLabView.swift": "DPOLabView",
    "DPOObjectiveCardView.swift": "DPOObjectiveCardView",
    "PreferencePairInspectorView.swift": "PreferencePairInspectorView",
}

ROOT_IDENTIFIERS = {
    "DPOLabView.swift": "training.dpo.root",
    "DPOObjectiveCardView.swift": "training.dpo.objective",
    "PreferencePairInspectorView.swift": "training.dpo.pairs",
}

ALLOWED_TOP_LEVEL_NAMES = {
    "DPOLabRegistration",
    "DPOFrozenReferenceSnapshot",
    "DPOKLStatusSnapshot",
    "DPOLabView",
    "DPOEquationAxis",
    "DPOObjectiveCardView",
    "DPOPreferencePairSnapshot",
    "PreferencePairInspectorView",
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
    "AppKit",
    "PipActuator",
    "ScreenCapture",
    "String(format:",
)


def _source(name: str) -> str:
    path = DPO_ROOT / name
    assert path.is_file(), f"missing M8·2 DPO Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def test_required_dpo_views_exist_and_are_public_self_contained() -> None:
    assert DPO_ROOT.is_dir()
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
            "struct TrainingLabView",
        ):
            assert reserved not in source
    swift_files = {path.name for path in DPO_ROOT.glob("*.swift")}
    assert swift_files == set(REQUIRED_FILES)
    # M8·1 top-level TrainingLab files stay untouched; DPO lives in its subdir.
    top_level = {path.name for path in TRAINING_ROOT.glob("*.swift")}
    assert "DPOLabView.swift" not in top_level
    assert "DPOObjectiveCardView.swift" not in top_level
    assert "PreferencePairInspectorView.swift" not in top_level


def test_no_forbidden_actuation_capture_or_native_import_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"


def test_every_dpo_view_has_voiceover_labels_identifiers_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source, f"{name} has no accessibility identifiers"
        assert ".accessibilityLabel(" in source, f"{name} has no accessibility labels"
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "Isolated" in source or "isolated" in source
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 3


def test_dpo_lab_view_surfaces_registration_and_all_panels() -> None:
    root = _source("DPOLabView.swift")
    for token in (
        'owningTicket = "M8·2"',
        'disclosureLevel = "L4"',
        'registrationID = "training.dpo"',
        'apiVersion = "m8.2.dpo.v1"',
        'lossDefinition = "dpo_sigmoid_pairwise_logratio"',
        "referenceFrozen = true",
        "referenceUpdatedByOptimizer = false",
        "betaIsMeasuredKL = false",
        "noAutoPromotion = true",
        "heldOutValidationGrantsPromotion = false",
        'promotionService = "m5.3.AtomicProfilePointerService"',
        "training.dpo.root",
        "training.dpo.isolation-badge",
        "training.dpo.isolation-banner",
        "training.dpo.reference-badge",
        "training.dpo.kl-status",
        "training.dpo.promotion-boundary",
        "DPOObjectiveCardView(",
        "PreferencePairInspectorView(",
        "Frozen reference model",
        "reference_frozen = true",
        "reference_updated_by_optimizer =",
        "KL not measured",
        "absent_reason",
        "schulman_k1_nats",
        "schulman_k3_nats",
        "nats",
        "No training result auto-promotes",
        "does not grant live promotion",
        "sandbox_validation",
        "M9 release gate",
        "external policy",
        "AtomicProfilePointerService",
        "TrainingPromotionService",
        "one-click rollback",
        "beta is NOT a measured KL divergence",
    ):
        assert token in root, f"DPOLabView missing {token}"


def test_objective_card_surfaces_named_equation_axes_and_beta_notice() -> None:
    objective = _source("DPOObjectiveCardView.swift")
    for token in (
        "training.dpo.objective",
        "training.dpo.objective.equation",
        "training.dpo.objective.beta-notice",
        "training.dpo.objective.axes",
        "training.dpo.objective.axis.",
        "L_DPO(pi_theta; pi_ref)",
        "log sigmoid",
        "beta",
        "NOT a measured KL divergence",
        "beta scales the reference-relative preference objective",
        "(batch, seq)",
        "vocab",
        "nats",
        "chosen_rejected",
        "maskAxes",
        "logprobUnits",
        "DPOEquationAxis",
    ):
        assert token in objective, f"DPOObjectiveCardView missing {token}"


def test_preference_pair_inspector_surfaces_masks_and_firewall() -> None:
    inspector = _source("PreferencePairInspectorView.swift")
    for token in (
        "training.dpo.pairs",
        "training.dpo.pairs.mask-note",
        "training.dpo.pairs.firewall-status",
        "training.dpo.preference-pair.",
        "Prompt tokens are masked 0",
        "response/END tokens are masked 1",
        "Swapped, duplicate, incomplete or token-identical pairs are rejected",
        "exact sample content hash",
        "task_id",
        "provenance lineage hash",
        "template-family",
        "same-template-different-seed",
        "A pixel hash alone is insufficient",
        "DPOPreferencePairSnapshot",
        "chosenSupervisedTokens",
        "rejectedSupervisedTokens",
        "templateFamily",
        "lineageSHA256",
    ):
        assert token in inspector, f"PreferencePairInspectorView missing {token}"
