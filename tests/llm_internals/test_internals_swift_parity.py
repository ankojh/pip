"""Static Swift parity/accessibility checks for M7·1 LLM internals L4 views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate owned
source files, public view contracts, VoiceOver identifiers/labels, keyboard
hooks, closed-model boundary/cross-model disclosure/capture byte-cap gauge,
unsupported-panel reasons, forbidden native tokens and the frozen L4 tab
registration seam. Native SwiftUI build/tests remain unverified on this host.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LLM_ROOT = REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "LLMWorkbench" / "Internals"
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "InternalsLabView.swift": "InternalsLabView",
    "TokenizerEmbeddingView.swift": "TokenizerEmbeddingView",
    "ActivationSurgeryView.swift": "ActivationSurgeryView",
    "LogitLensView.swift": "LogitLensView",
    "GradientSaliencyView.swift": "GradientSaliencyView",
}

ROOT_IDENTIFIERS = {
    "InternalsLabView.swift": "internals.lab.root",
    "TokenizerEmbeddingView.swift": "internals.tokenizer.root",
    "ActivationSurgeryView.swift": "internals.surgery.root",
    "LogitLensView.swift": "internals.lens.root",
    "GradientSaliencyView.swift": "internals.gradient.root",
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
    path = LLM_ROOT / name
    assert path.is_file(), f"missing M7·1 LLM internals Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def test_required_internals_views_exist_and_are_public_self_contained() -> None:
    assert LLM_ROOT.is_dir()
    allowed_prefixed = set(REQUIRED_FILES.values())
    for name, view_name in REQUIRED_FILES.items():
        source = _source(name)
        assert f"public struct {view_name}: View" in source
        imports = set(
            re.findall(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)$", source, re.MULTILINE)
        )
        assert imports == {"SwiftUI"}, f"{name} imports unexpected modules: {imports}"
        declarations = re.findall(
            r"^(?:public\s+|internal\s+|private\s+|fileprivate\s+)?"
            r"(?:final\s+)?(?:struct|class|enum|protocol|typealias|func|let|var)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)",
            source,
            re.MULTILINE,
        )
        assert declarations, f"{name} declares no Swift types"
        assert [
            item
            for item in declarations
            if not item.startswith("Internals") and item not in allowed_prefixed
        ] == []
        for reserved in (
            "struct MemoryView",
            "struct AgentWorkbenchView",
            "struct L4WorkbenchRootView",
            "struct L4WorkbenchShell",
            "struct CompareTabView",
            "struct L4WorkbenchRegistry",
        ):
            assert reserved not in source


def test_no_forbidden_actuation_capture_or_native_import_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        for token in ("CGEvent", "AXUIElement", "IPC", "Pasteboard"):
            assert token not in source, f"{name} references forbidden native token {token!r}"


def test_tab_registration_contract_uses_frozen_m51_registry_without_editing_shell() -> None:
    lab = _source("InternalsLabView.swift")
    assert "public enum InternalsTabRegistration" in lab
    assert 'public static let owningTicket = "M7·1"' in lab
    assert "public static let tab: L4WorkbenchTab = .llm" in lab
    assert 'public static let registrationID = "llm"' in lab
    assert 'public static let disclosureLevel = "L4"' in lab
    assert "try registry.register(.llm) { AnyView(InternalsLabView()) }" in lab
    assert "public static func register(in registry: L4WorkbenchRegistry" in lab
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "try? register(.llm)" not in registry
    assert "InternalsLabView" not in registry
    assert "case llm" in registry


def test_every_view_has_accessibility_labels_identifiers_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert 'accessibilityIdentifier("' in source
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "Isolated · Zero Live Desktop Input" in source or "L4Isolation.badge" in source
        assert "InternalsCrossModelDisclosureBanner" in source
        assert "InternalsCaptureBudgetGaugeView" in source
        assert "InternalsClosedModelBoundaryBanner" in source
        assert "hidden internals" in source
        assert "Unsupported-panel reasons" in source
        assert "Cross-model comparison" in source or "Cross-model" in source
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 8


def test_closed_model_boundary_cross_model_disclosure_and_capture_gauge() -> None:
    lab = _source("InternalsLabView.swift")
    assert 'accessibilityIdentifier("internals.isolation.banner")' in lab
    assert 'accessibilityIdentifier("internals.closed-model.banner")' in lab
    assert 'accessibilityIdentifier("internals.cross-model.notice")' in lab
    assert 'accessibilityIdentifier("internals.cross-model.reveals-false")' in lab
    assert 'accessibilityIdentifier("internals.capture.gauge")' in lab
    assert 'accessibilityIdentifier("internals.unsupported-panels")' in lab
    assert 'accessibilityIdentifier("internals.panel.unavailable")' in lab
    assert "Closed or remote API" in lab
    assert "zero live desktop input" in lab
    assert "does not reveal" in lab
    assert "hidden internals" in lab
    assert "Capture byte-cap gauge" in lab
    assert "Hard cap enforced" in lab
    assert "CaptureBudgetExceededError" in lab
    assert "Unsupported-panel reasons" in lab
    assert "revealsHiddenInternals" in lab
    assert "hardCapEnforced" in lab
    assert "gaugeFraction" in lab
    assert "never blocks the UI or Stop path" in lab
    assert "M7·1" in lab and "L4" in lab
    assert "disabled with an explicit reason" in lab


def test_tokenizer_embedding_view_encodes_prompt_template_image_and_embedding_controls() -> None:
    source = _source("TokenizerEmbeddingView.swift")
    for token in (
        "Raw message array",
        "Chat template rendering",
        "Special tokens",
        "Image patch spans & counts",
        "Exact token IDs",
        "Side-by-side tokenizer comparison",
        "Soft-prompt / virtual-token injection",
        "Direct input-embedding perturbation",
        "Reset soft prompt / verify clean parity",
        "Active soft prompt after reset",
        "internals.tokenizer.messages",
        "internals.tokenizer.template",
        "internals.tokenizer.specials",
        "internals.tokenizer.image-patches",
        "internals.tokenizer.token-ids",
        "internals.tokenizer.compare",
        "internals.tokenizer.soft-prompt",
        "internals.tokenizer.soft-prompt.inject",
        "internals.tokenizer.perturbation",
        "internals.tokenizer.perturbation.mode",
        "internals.tokenizer.perturbation.apply",
        "internals.tokenizer.reset",
        "internals.tokenizer.restoration-status",
        "does not reveal",
        "hidden internals",
        "capture",
    ):
        assert token in source, f"TokenizerEmbeddingView missing {token!r}"


def test_activation_surgery_view_encodes_operations_and_non_claims() -> None:
    source = _source("ActivationSurgeryView.swift")
    for token in (
        "Activation patching",
        "Head ablation",
        "Neuron ablation",
        "Steering vector",
        "Clean → corrupted activation transfer",
        "zero/mean",
        "mean",
        "Steering-vector injection",
        "Normalize direction",
        "Reset & verify baseline parity",
        "Restoration parity",
        "base weights preserved",
        "does not mutate base weights",
        "Not implemented or claimed by M7·1",
        "MoE router gate",
        "Tuned lens and SAE",
        "Attention-mask editing",
        "Layer skipping",
        "direct K/V cache editing",
        "owned by M7·4",
        "owned by M7·3",
        "owned by M7·2",
        "internals.surgery.mode",
        "internals.surgery.patch",
        "internals.surgery.head-ablation",
        "internals.surgery.neuron-ablation",
        "internals.surgery.steering",
        "internals.surgery.run",
        "internals.surgery.reset",
        "internals.surgery.restoration",
        "internals.surgery.unsupported",
        "isolated",
    ):
        assert token in source, f"ActivationSurgeryView missing {token!r}"


def test_logit_lens_view_declares_baseline_only_and_tuned_lens_sae_boundary() -> None:
    source = _source("LogitLensView.swift")
    for token in (
        "Baseline Logit Lens",
        "Baseline logit lens only",
        "final layer norm and LM head",
        "Tuned lens and SAE feature probes belong to M7·4",
        "not implemented or advertised here",
        "tunedLensAvailable = false",
        "saeFeatureProbesAvailable = false",
        "Target-minus-foil logit trajectory",
        "Layer-by-layer token probabilities",
        "internals.lens.target-foil",
        "internals.lens.position",
        "internals.lens.layers",
        "internals.lens.margin-trajectory",
        "internals.lens.scope-note",
        "internals.lens.tuned-not-available",
        "internals.lens.run",
    ):
        assert token in source, f"LogitLensView missing {token!r}"


def test_gradient_saliency_view_encodes_objective_saliency_fd_and_limits() -> None:
    source = _source("GradientSaliencyView.swift")
    for token in (
        "Named logit objective",
        "objective = ",
        "Input-embedding gradients and grad * input saliency",
        "Activation-site gradient attribution",
        "Finite-difference verification",
        "central",
        "allChecksPassed",
        "does not prove causal mechanism",
        "never reveals a closed or everyday model",
        "internals.gradient.objective",
        "internals.gradient.target-foil",
        "internals.gradient.saliency",
        "internals.gradient.dimensions",
        "internals.gradient.activation-sites",
        "internals.gradient.finite-difference",
        "internals.gradient.limits",
        "internals.gradient.run",
    ):
        assert token in source, f"GradientSaliencyView missing {token!r}"
