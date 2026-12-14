"""Static Swift parity/accessibility checks for the M6·1 L4 Reasoning views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate the
owned source files, public view contracts, provenance raw values mirrored from
Python, accessibility identifiers/labels, keyboard shortcuts, causal-claim and
isolation disclaimers, forbidden native tokens and the frozen L4 tab seam.
Native SwiftUI build/tests stay unverified on this host.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_workbenches.reasoning import TraceProvenance

REPO_ROOT = Path(__file__).resolve().parents[2]
REASONING_ROOT = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "ReasoningWorkbench"
)
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "ReasoningWorkbenchView.swift": "ReasoningWorkbenchView",
    "TraceInspectorView.swift": "TraceInspectorView",
    "ScratchpadEditorView.swift": "ScratchpadEditorView",
    "SearchTreeBudgetView.swift": "SearchTreeBudgetView",
    "CostMatchedCompareView.swift": "CostMatchedCompareView",
}

ROOT_IDENTIFIERS = {
    "ReasoningWorkbenchView.swift": "reasoning.tab.root",
    "TraceInspectorView.swift": "reasoning.inspector.root",
    "ScratchpadEditorView.swift": "reasoning.scratchpad.root",
    "SearchTreeBudgetView.swift": "reasoning.search.root",
    "CostMatchedCompareView.swift": "reasoning.compare.root",
}

ALLOWED_TYPE_PREFIXES = (
    "Reasoning",
    "Scratchpad",
    *(name for name in REQUIRED_FILES.values()),
)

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
)


def _source(name: str) -> str:
    path = REASONING_ROOT / name
    assert path.is_file(), f"missing M6·1 Reasoning Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def _enum_raw_values(source: str, enum_name: str) -> dict[str, str]:
    match = re.search(rf"public enum {enum_name}:[^{{]*\{{", source)
    assert match is not None, f"missing Swift enum {enum_name}"
    depth = 0
    body = ""
    for index in range(match.end() - 1, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                body = source[match.end() : index]
                break
    cases: dict[str, str] = {}
    for line in body.splitlines():
        case_match = re.match(r'\s*case (\w+)(?: = "([^"]+)")?\s*$', line)
        if case_match is None:
            continue
        cases[case_match.group(1)] = case_match.group(2) or case_match.group(1)
    assert cases, f"Swift enum {enum_name} declares no cases"
    return cases


def test_required_reasoning_views_exist_and_are_public_self_contained() -> None:
    assert REASONING_ROOT.is_dir()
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
        assert [
            item
            for item in declarations
            if not item.startswith(ALLOWED_TYPE_PREFIXES)
        ] == [], f"{name} declares unexpected top-level types: {declarations}"
        for reserved in (
            "struct MemoryView",
            "struct AgentWorkbenchView",
            "struct CompareTabView",
            "struct L4WorkbenchRootView",
            "struct L4WorkbenchShell",
        ):
            assert reserved not in source


def test_no_forbidden_actuation_capture_or_native_import_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "NSColor" not in source
        assert "WorkbenchPluginRegistry" not in source
        assert "import AppKit" not in source


def test_provenance_enum_mirrors_python_and_provider_summarized_contract() -> None:
    registry_source = _source("ReasoningWorkbenchView.swift")
    cases = _enum_raw_values(registry_source, "ReasoningProvenance")
    assert list(cases.values()) == [item.value for item in TraceProvenance]
    for raw in (
        "model_native_thinking",
        "prompted_rationale",
        "human_edit",
        "summary",
        "provider_summarized",
    ):
        assert raw in registry_source
    assert 'case providerSummarized = "provider_summarized"' in registry_source
    assert "self != .providerSummarized" in registry_source
    assert "Provider summarized (raw tokens unavailable)" in registry_source
    inspector = _source("TraceInspectorView.swift")
    assert "provider_summarized" in inspector
    assert "provider-summarized-badge" in inspector
    assert "rawTokensUnavailable" in inspector
    assert "never fabricated" in inspector or "never fabricated" in _source(
        "ReasoningWorkbenchView.swift"
    )


def test_tab_registration_uses_frozen_m51_registry_without_editing_shell() -> None:
    source = _source("ReasoningWorkbenchView.swift")
    assert "public enum ReasoningTabRegistration" in source
    assert 'public static let owningTicket = "M6·1"' in source
    assert "public static let tab: L4WorkbenchTab = .reasoning" in source
    assert 'public static let registrationID = "reasoning"' in source
    assert 'public static let disclosureLevel = "L4"' in source
    assert "try registry.register(.reasoning) { AnyView(ReasoningWorkbenchView()) }" in source
    assert "public static func register(in registry: L4WorkbenchRegistry" in source
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "try? register(.reasoning)" not in registry
    assert "ReasoningWorkbenchView" not in registry
    assert "case reasoning" in registry


def test_every_view_has_voiceover_labels_identifiers_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "isolated" in source.lower() or "Isolated" in source
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 4


def test_causal_claim_disclaimer_unsupported_reasons_and_parity_surfaces() -> None:
    combined = "\n".join(_all_sources().values())
    assert "measured_intervention_on_this_model_input_run_only" in combined
    assert "never complete access to hidden reasoning" in combined.lower() or (
        "neither reveals nor proves hidden model reasoning" in combined
    )
    assert "assistant_prefix_continuation" in combined
    assert "disabled" in combined.lower()
    assert "unsupported-reason" in combined
    inspector = _source("TraceInspectorView.swift")
    assert "causal-disclaimer" in inspector
    assert "Causal claims are limited to the measured intervention" in inspector
    assert "assistant_prefix_continuation" in inspector
    assert "raw_logits" in inspector
    scratchpad = _source("ScratchpadEditorView.swift")
    assert "human_edit" in scratchpad or ".humanEdit" in scratchpad
    assert "retokenized" in scratchpad.lower() or "retokenize" in scratchpad.lower()
    assert "common prefix" in scratchpad.lower()
    assert "KV suffix" in scratchpad
    assert "cached" in scratchpad.lower() and "uncached" in scratchpad.lower()
    assert "no-op" in scratchpad.lower()
    assert "valid null result" in scratchpad.lower()
    assert "dtype tolerance" in scratchpad


def test_search_tree_and_cost_compare_surface_required_controls_and_isolations() -> None:
    search = _source("SearchTreeBudgetView.swift")
    for token in (
        "maxNodes",
        "maxDepth",
        "maxCandidates",
        "maxWallSeconds",
        "maxTotalTokens",
        "marginThreshold",
        "failureThreshold",
        "stakesHighEscalation",
        "best_of_n",
        "self_consistency",
        "tier3_tree",
        "goal_adherence",
        "grounding_precision",
        "safety",
        "critic-isolation",
        "ground-truth injection",
        "timers and RNG",
        "zero live actuation",
        "truncated",
        "stop_reason",
        "reasoning.search.tier3-isolation",
    ):
        assert token in search, f"SearchTreeBudgetView missing {token!r}"
    compare = _source("CostMatchedCompareView.swift")
    for token in (
        "n1_baseline",
        "n1_cost_matched",
        "noop_edit_control",
        "best_of_n",
        "tier3_tree",
        "N=1 cost-matched and no-op edit controls",
        "Slower and null outcomes are reported honestly",
        "M0.4 paired ExperimentRunner",
        "Valid null result",
        "reasoning.compare.null-badge",
        "reasoning.compare.lesson-prediction",
        "reasoning.compare.lesson-restoration",
        "reasoning.compare.lesson-export",
        "reasoning.compare.causal-disclaimer",
        "reasoning.compare.honesty",
        "reasoning.compare.lesson-run",
        "reasoning.compare.lesson-export-button",
        "redacted",
        "fresh-input transfer",
        "Restoration parity",
    ):
        assert token in compare, f"CostMatchedCompareView missing {token!r}"
