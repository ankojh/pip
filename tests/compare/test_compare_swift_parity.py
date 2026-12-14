"""Static Swift parity/accessibility checks for the M5·4 L4 Compare views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate the
owned source files, public view contracts, accessibility identifiers/labels,
keyboard hooks, isolation/cross-model/null-result disclosures, forbidden native
tokens and the frozen L4 tab registration seam. Native SwiftUI build/tests stay
unverified on this host.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPARE_ROOT = REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Compare"
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "CompareTabView.swift": "CompareTabView",
    "CompareSetupView.swift": "CompareSetupView",
    "TrajectoryDiffView.swift": "TrajectoryDiffView",
    "SweepMonitorView.swift": "SweepMonitorView",
    "LessonRunnerView.swift": "LessonRunnerView",
    "ConclusionCardView.swift": "ConclusionCardView",
}

ROOT_IDENTIFIERS = {
    "CompareTabView.swift": "compare.tab.root",
    "CompareSetupView.swift": "compare.setup.root",
    "TrajectoryDiffView.swift": "compare.trajectory.root",
    "SweepMonitorView.swift": "compare.sweep.root",
    "LessonRunnerView.swift": "compare.lesson.root",
    "ConclusionCardView.swift": "compare.conclusion.root",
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
)


def _source(name: str) -> str:
    path = COMPARE_ROOT / name
    assert path.is_file(), f"missing M5·4 Compare Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def test_required_compare_views_exist_and_are_public_self_contained() -> None:
    assert COMPARE_ROOT.is_dir()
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
        allowed_top_level = set(REQUIRED_FILES.values())
        assert [
            item
            for item in declarations
            if not item.startswith("Compare") and item not in allowed_top_level
        ] == []
        # No M5·1/M5·2/M5·3 symbol collisions.
        for reserved in (
            "struct MemoryView",
            "struct AgentWorkbenchView",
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


def test_tab_registration_contract_uses_frozen_m51_registry_without_editing_shell() -> None:
    tab_source = _source("CompareTabView.swift")
    assert "public enum CompareTabRegistration" in tab_source
    assert 'public static let owningTicket = "M5·4"' in tab_source
    assert "public static let tab: L4WorkbenchTab = .compare" in tab_source
    assert "public static let registrationID = \"compare\"" in tab_source
    assert "public static let disclosureLevel = \"L4\"" in tab_source
    assert "try registry.register(.compare) { AnyView(CompareTabView()) }" in tab_source
    assert "public static func register(in registry: L4WorkbenchRegistry" in tab_source
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    # M5·4 owns Compare registration; M5·1's shell must not register it itself.
    assert "try? register(.compare)" not in registry
    assert "CompareTabView" not in registry
    assert "case compare" in registry


def test_every_view_has_voiceover_labels_identifiers_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "Isolated" in source or "isolated" in source
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 4


def test_isolation_banner_cross_model_and_null_result_badges_are_present() -> None:
    tab = _source("CompareTabView.swift")
    assert 'accessibilityIdentifier("compare.isolation.banner")' in tab
    assert "Isolated predict-only research: zero live desktop input" in tab
    assert "Isolated · Zero Live Desktop Input" not in tab or "L4Isolation.badge" in tab
    assert "L4Isolation.executionMode" not in tab or "predict_only_isolated" in tab

    setup = _source("CompareSetupView.swift")
    assert 'accessibilityIdentifier("compare.setup.cross-model-badge")' in setup
    assert "Cross-model limit badge" in setup
    assert "hidden internals" in setup

    lesson = _source("LessonRunnerView.swift")
    assert 'accessibilityIdentifier("compare.lesson.cross-model-badge")' in lesson
    assert 'accessibilityIdentifier("compare.lesson.null-badge")' in lesson
    assert "Valid null result" in lesson
    assert "hidden internals" in lesson

    conclusion = _source("ConclusionCardView.swift")
    assert 'accessibilityIdentifier("compare.conclusion.cross-model-badge")' in conclusion
    assert 'accessibilityIdentifier("compare.conclusion.null-badge")' in conclusion
    assert "Valid null result" in conclusion
    assert "hidden internals" in conclusion

    trajectory = _source("TrajectoryDiffView.swift")
    assert "valid null" in trajectory.lower()
    assert "timeout" in trajectory.lower()
    assert "inconclusive" in trajectory.lower()
    assert 'accessibilityIdentifier("compare.trajectory.issues")' in trajectory


def test_compare_setup_encodes_no_code_selection_and_retained_data_blocking() -> None:
    setup = _source("CompareSetupView.swift")
    for token in (
        "Frozen inputs & world snapshots",
        "Baseline / variant / control arms",
        "Predeclared hypothesis, primary metric & minimum effect",
        "Requested vs effective settings",
        "Determinism, stochasticity & cross-model limits",
        "Missing retained data blocks rerun",
        "Never reconstructed",
        "compare.setup.run",
        "compare.setup.export",
        "compare.setup.missing-data",
        "compare.setup.baseline-arm",
        "compare.setup.variant-arm",
        "compare.setup.control.",
        "compare.setup.hypothesis",
        "compare.setup.metric",
        "compare.setup.minimum-effect",
        "compare.setup.hashes",
        "baselineHash",
        "inputHash",
        "requested",
        "effective",
    ):
        assert token in setup, f"CompareSetupView missing {token!r}"


def test_trajectory_diff_shows_denominators_uncertainty_cost_and_subgoal_step_modes() -> None:
    trajectory = _source("TrajectoryDiffView.swift")
    for token in (
        "By step",
        "By subgoal",
        "never paired for divergent paths",
        "denominatorLabel",
        "completed \\(row.denominatorLabel)",
        "ciText",
        "spreadText",
        "steps",
        "tokens",
        "elapsedMilliseconds",
        "timeoutCount",
        "errorCount",
        "inconclusiveCount",
        "nullCount",
        "falseCompletions",
        "Preserved timeouts, errors, inconclusive and null results",
        "compare.trajectory.alignment-picker",
        "compare.trajectory.denominator.",
        "compare.trajectory.issue.",
        "compare.trajectory.step-pairing-flag",
    ):
        assert token in trajectory, f"TrajectoryDiffView missing {token!r}"


def test_sweep_monitor_encodes_caps_preflight_and_safe_cancellation() -> None:
    sweep = _source("SweepMonitorView.swift")
    for token in (
        "maxCandidates",
        "maxMemoryBytes",
        "maxWallTimeMilliseconds",
        "ResearchResourcePreflight",
        "Preflight passed",
        "Preflight blocked",
        "requestCancel()",
        "Canceled safely",
        "completed candidate result(s) recorded intact",
        "skipped",
        "compare.sweep.cancel",
        "compare.sweep.caps",
        "compare.sweep.preflight",
        "compare.sweep.partial",
        "compare.sweep.stop-reason",
        "compare.sweep.candidate.",
        ".keyboardShortcut(.cancelAction)",
    ):
        assert token in sweep, f"SweepMonitorView missing {token!r}"


def test_lesson_runner_encodes_plugin_contract_controls_and_export() -> None:
    lesson = _source("LessonRunnerView.swift")
    for token in (
        "Learner prediction prompt & typed capture",
        "Named equation",
        "Equation expression:",
        "Axes:",
        "Units:",
        "Intervention, no-op & matched unrelated controls",
        "No-op control",
        "Matched unrelated control",
        "Restoration check",
        "Fresh-input transfer",
        "Frozen example & pinned hashes",
        "Run lesson",
        "Export redacted manifest",
        "Redacted reproducible manifest exported",
        "compare.lesson.prediction",
        "compare.lesson.expected-direction",
        "compare.lesson.equation",
        "compare.lesson.arms",
        "compare.lesson.restoration",
        "compare.lesson.fresh-transfer",
        "compare.lesson.run",
        "compare.lesson.export",
        "compare.lesson.frozen-hashes",
    ):
        assert token in lesson, f"LessonRunnerView missing {token!r}"


def test_conclusion_card_encodes_immutable_links_limits_and_redaction() -> None:
    conclusion = _source("ConclusionCardView.swift")
    for token in (
        "Immutable conclusion record",
        "Prediction",
        "Observed effect",
        "Interpretation limits (stochasticity & cross-model)",
        "Follow-up hypothesis",
        "Linked immutable trials & experiment manifest",
        "Trial IDs",
        "Experiment manifest sha256",
        "Experiment result sha256",
        "Redacted export: zero raw secrets/PII",
        "nullResultIsValid",
        "nullResultObserved",
        "stochasticLimitPresent",
        "crossModelLimitPresent",
        "compare.conclusion.prediction",
        "compare.conclusion.observed",
        "compare.conclusion.limits",
        "compare.conclusion.follow-up",
        "compare.conclusion.trials",
        "compare.conclusion.manifest",
        "compare.conclusion.result-hash",
        "compare.conclusion.redaction",
    ):
        assert token in conclusion, f"ConclusionCardView missing {token!r}"
