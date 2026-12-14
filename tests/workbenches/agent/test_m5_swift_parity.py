"""Structural parity checks for the M5·1 Swift L4 shell and Agent Workbench.

Swift is not available on this Linux host, so this suite proves the statically
checkable invariants: required modules exist, the isolation badge and capability
boundary are permanent, no L4 source touches an actuator/capture/permission API,
the tab and Agent subview registries mirror the Python frozen enums, the step
graph mirrors all eight hook stages, the `MemoryView` seat stays reserved for
M5·2, and the XCTest suite covers the acceptance behaviours.

Behavioural Swift coverage lives in `app/Tests/PipAppTests/L4AgentWorkbenchTests.swift`
and is run by `swift test` on macOS (unverified on linux-x64).
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_core.schemas.goldens import repo_root
from pip_workbenches.agent.hooks_lab import STAGE_ORDER
from pip_workbenches.agent.isolation import (
    AGENT_SUBVIEW_ORDER,
    WORKBENCH_TAB_ORDER,
    AgentSubview,
)

APP_ROOT = repo_root() / "app"
PIPAPP_ROOT = APP_ROOT / "PipApp"
L4_ROOT = PIPAPP_ROOT / "L4Workbenches"
SHELL_ROOT = L4_ROOT / "Shell"
AGENT_ROOT = L4_ROOT / "AgentWorkbench"
TESTS_ROOT = APP_ROOT / "Tests" / "PipAppTests"

REQUIRED_SOURCES = {
    "Shell/L4WorkbenchShell.swift": SHELL_ROOT / "L4WorkbenchShell.swift",
    "Shell/L4TabRegistry.swift": SHELL_ROOT / "L4TabRegistry.swift",
    "AgentWorkbench/AgentWorkbenchView.swift": AGENT_ROOT / "AgentWorkbenchView.swift",
    "AgentWorkbench/StepGraphHookView.swift": AGENT_ROOT / "StepGraphHookView.swift",
    "AgentWorkbench/GroundingLabView.swift": AGENT_ROOT / "GroundingLabView.swift",
    "AgentWorkbench/ActionSchemaEditorView.swift": (
        AGENT_ROOT / "ActionSchemaEditorView.swift"
    ),
    "AgentWorkbench/ContextPatchBranchView.swift": (
        AGENT_ROOT / "ContextPatchBranchView.swift"
    ),
    "Tests/PipAppTests/L4AgentWorkbenchTests.swift": (
        TESTS_ROOT / "L4AgentWorkbenchTests.swift"
    ),
}

REQUIRED_XCTESTS = {
    "testIsolationBadgeIsPermanent",
    "testZeroLiveActuatorHandleRejectsDispatch",
    "testOpeningAndClosingSideToolsLeavesL0ToL2Untouched",
    "testSideToolsShortcutNeverChangesOperatorDepth",
    "testShellNeverAutoOpensDuringComputerUse",
    "testTabRegistryShowsHonestUnavailableUntilRegistered",
    "testAgentMemorySlotFallsBackUntilM52Registers",
    "testStepGraphCoversAllEightStagesAndGuardedStages",
    "testHookAttachmentAndRecordedDiff",
    "testGroundingLabChannelsOverlayAndComparison",
    "testGroundingLabRetinaCoordinatesAndOverlayCount",
    "testActionSchemaAlwaysRoutesThroughPolicy",
    "testExperimentVerifierIsNeverAuthoritative",
    "testLockedSafetyEnvelopeCannotBeDropped",
    "testIsolatedBranchKeepsBaselineImmutable",
    "testSubgoalAlignedComparisonDoesNotPairStepNumbers",
}

FORBIDDEN_L4_ACTUATION_TOKENS = (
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
)
"""Native effect/permission APIs no L4 view or shell may reference."""


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required M5·1 Swift file {path}"
    return path.read_text(encoding="utf-8")


def _l4_sources() -> dict[str, str]:
    return {
        str(path.relative_to(L4_ROOT)): path.read_text(encoding="utf-8")
        for path in sorted(L4_ROOT.rglob("*.swift"))
    }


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
        case_match = re.match(r"\s*case (\w+)(?: = \"([^\"]+)\")?\s*$", line)
        if case_match is None:
            continue
        cases[case_match.group(1)] = case_match.group(2) or case_match.group(1)
    assert cases, f"Swift enum {enum_name} declares no cases"
    return cases


def test_required_m51_sources_and_xctests_exist() -> None:
    for label, path in REQUIRED_SOURCES.items():
        assert path.is_file(), f"missing required M5·1 source {label}"
    tests = _read(TESTS_ROOT / "L4AgentWorkbenchTests.swift")
    missing = sorted(name for name in REQUIRED_XCTESTS if f"func {name}(" not in tests)
    assert not missing, f"missing XCTest coverage: {missing}"
    test_count = len(re.findall(r"func test\w+\(", tests))
    assert test_count >= 16, f"expected at least 16 L4 XCTests, found {test_count}"
    assert "@testable import PipShell" in tests
    # No M5·1-owned source declares MemoryView; that file is exclusively M5·2's.
    m51_combined = "\n".join(
        src
        for rel, src in _l4_sources().items()
        if rel != "AgentWorkbench/MemoryView.swift"
    )
    assert "struct MemoryView" not in m51_combined
    assert "class MemoryView" not in m51_combined


def test_isolation_badge_and_capability_boundary_are_permanent() -> None:
    shell = _read(SHELL_ROOT / "L4WorkbenchShell.swift")
    agent = _read(AGENT_ROOT / "AgentWorkbenchView.swift")
    for source in (shell, agent):
        assert "Isolated · Zero Live Desktop Input" in source or "L4Isolation.badge" in source
    assert 'public static let badge = "Isolated · Zero Live Desktop Input"' in shell
    assert 'public static let executionMode = "predict_only_isolated"' in shell
    assert "public static let liveActuatorAvailable = false" in shell
    assert "autoOpensDuringComputerUse = false" in shell
    assert "L4DesktopDispatchGuard" in shell
    assert "throw L4DispatchError.actuationForbidden" in shell
    assert "deniedCapabilities" in shell
    assert '"cg_event_post"' in shell and '"hid_event_post"' in shell
    assert "isReleasedWhenClosed = false" in shell
    assert "NSHostingView" in shell
    assert "L4WorkbenchRootView" in shell
    # The shell takes the operator ladder read-only: it never mutates depth or
    # pause/selection state.
    assert "preservedL0L2" in shell
    assert "assertL0L2Untouched" in shell
    assert "ladder.depth =" not in shell
    assert "ladder.selectedStepId =" not in shell
    assert "ladder.isPaused =" not in shell
    assert "preserveContext" not in shell


def test_no_l4_source_reaches_a_live_actuator_capture_or_permission_api() -> None:
    for relative, source in _l4_sources().items():
        for token in FORBIDDEN_L4_ACTUATION_TOKENS:
            assert token not in source, f"{relative} references forbidden API {token}"
        assert "import AppKit" not in source or relative == "Shell/L4WorkbenchShell.swift"
        # No file outside the shell imports AppKit; no L4 file imports Actuator/Capture.
        for module in (
            "import PipActuator",
            "import Capture",
            "import Permissions",
            "import Safety",
        ):
            assert module not in source, f"{relative} imports forbidden module {module}"


def test_tab_registry_mirrors_python_workbench_ids_and_unavailable_notices() -> None:
    registry = _read(SHELL_ROOT / "L4TabRegistry.swift")
    tabs = _enum_raw_values(registry, "L4WorkbenchTab")
    assert list(tabs.values()) == [member.value for member in WORKBENCH_TAB_ORDER]
    assert "public final class L4WorkbenchRegistry" in registry
    assert "L4WorkbenchRegistry.frozenAPIVersion" not in registry
    assert 'public static let frozenAPIVersion = "m5.1.l4-tabs.v1"' in registry
    assert "public func register(" in registry
    assert "public func freeze()" in registry
    assert "public func resolve(" in registry
    assert "Nothing is rendered until its owning ticket registers a view" in registry
    assert "case unavailable(L4TabUnavailableNotice)" in registry
    assert "try? register(.agent) { AnyView(AgentWorkbenchView()) }" in registry
    # Only the Agent tab registers by default; LLM/Reasoning/RSI/Compare wait for owners.
    for other in (
        "try? register(.llm)",
        "try? register(.reasoning)",
        "try? register(.rsi)",
        "try? register(.compare)",
    ):
        assert other not in registry
    for raw in ("llm", "reasoning", "rsi", "compare"):
        assert f"case {raw}" in registry


def test_agent_subview_registry_reserves_memory_seat_for_m52() -> None:
    registry = _read(SHELL_ROOT / "L4TabRegistry.swift")
    subviews = _enum_raw_values(registry, "L4AgentSubview")
    assert [value for value in subviews.values()] == [
        member.value for member in AGENT_SUBVIEW_ORDER
    ]
    assert subviews["stepGraph"] == AgentSubview.STEP_GRAPH.value
    assert subviews["groundingLab"] == AgentSubview.GROUNDING_LAB.value
    assert subviews["schemaEditor"] == AgentSubview.SCHEMA_EDITOR.value
    assert subviews["contextPatch"] == AgentSubview.CONTEXT_PATCH.value
    assert subviews["memory"] == AgentSubview.MEMORY.value
    assert "public final class L4AgentSubviewRegistry" in registry
    assert "static let shared = L4AgentSubviewRegistry()" in registry
    assert "try? register(.stepGraph)" in registry
    assert "try? register(.groundingLab)" in registry
    assert "try? register(.schemaEditor)" in registry
    assert "try? register(.contextPatch)" in registry
    assert "try? register(.memory)" not in registry
    assert "M5·2" in registry and "MemoryView" in registry
    assert "no placeholder memory data is shown" in registry
    assert "Owned by M5·2" not in registry  # keep ownership in the enum + notices


def test_step_graph_mirrors_all_eight_hook_stages() -> None:
    source = _read(AGENT_ROOT / "StepGraphHookView.swift")
    stage_cases = _enum_raw_values(source, "L4HookStage")
    assert list(stage_cases.values()) == [stage.value for stage in STAGE_ORDER]
    assert len(stage_cases) == 8
    assert "case .onReview" in source and "case .onVerify" in source
    assert "isGuarded" in source
    assert "immutable policy gate" in source
    assert "independent evaluator" in source
    assert "public enum L4HookMode" in source
    assert 'case readOnlyTap = "read_only_tap"' in source
    assert 'case mutatingMiddleware = "mutating_middleware"' in source
    assert "L4HookDiffRecord" in source
    assert "beforeHash" in source and "afterHash" in source
    assert "isolated predict-only fork" in source


def test_grounding_schema_and_patch_views_encode_their_invariants() -> None:
    grounding = _read(AGENT_ROOT / "GroundingLabView.swift")
    channels = _enum_raw_values(grounding, "L4PerceptionChannel")
    assert set(channels.values()) == {"pixels", "zoom_crop", "ax", "ocr", "set_of_mark"}
    assert "model_px ↔ capture_px ↔ desktop_pt" in grounding
    assert "isolated copy" in grounding
    assert "Head-to-head grounding compare" in grounding
    assert "isMandatory" in grounding
    assert "Set-of-Mark" in grounding

    schema = _read(AGENT_ROOT / "ActionSchemaEditorView.swift")
    assert "immutable M2·1 policy gate" in schema
    assert "never the independent evaluator" in schema
    assert 'independentEvaluatorAuthority = "pip_eval.independent_evaluator"' in schema
    assert "public var canAllowWithoutPolicyGate: Bool { false }" in schema
    assert "public var experimentVerifierCanBeAuthoritative: Bool { false }" in schema
    assert "reservedVerifierIDs" in schema
    assert "routedThroughPolicy" in schema

    patch = _read(AGENT_ROOT / "ContextPatchBranchView.swift")
    assert "Safety envelope locked" in patch
    assert "stay locked" in patch
    assert "baseline is never mutated" in patch
    assert "never by step number" in patch
    assert "public let safetyEnvelopeLocked = true" in patch
    assert "public let policyGateLocked = true" in patch
    assert "predict_only_isolated" in patch or "L4Isolation.executionMode" in patch
    assert "tokenLabel" in patch
    assert "public struct L4SubgoalAlignment" in patch


def test_agent_workbench_registers_tab_and_shared_notice() -> None:
    agent = _read(AGENT_ROOT / "AgentWorkbenchView.swift")
    assert "public struct AgentWorkbenchView" in agent
    assert "L4Isolation.badge" in agent
    assert "L4UnavailableWorkbenchView" in agent
    assert "ForEach(L4AgentSubview.allCases)" in agent
    assert "subviews.resolve(selectedSubview)" in agent
    registry = _read(SHELL_ROOT / "L4TabRegistry.swift")
    assert "public struct L4UnavailableWorkbenchView" in registry
    shell = _read(SHELL_ROOT / "L4WorkbenchShell.swift")
    assert "ForEach(L4WorkbenchTab.allCases)" in shell
    assert "registry.resolve(selectedTab)" in shell
    assert "L4ShortcutRouter" in shell
    assert "case .openSideTools" not in shell  # routed via guard shortcut == .openSideTools
    assert "shortcut == .openSideTools" in shell


def test_shell_shortcut_is_additive_and_never_rewrites_the_ladder() -> None:
    shell = _read(SHELL_ROOT / "L4WorkbenchShell.swift")
    # The router intercepts only openSideTools and delegates everything else.
    assert "guard shortcut == .openSideTools else" in shell
    assert "ladder.handle(shortcut)" in shell
    assert "shell.open(tab: .agent, from: .keyboardShortcut, ladder: ladder)" in shell
    assert "L4WorkbenchShell.shortcutDescription" in shell
    assert "autoOpensDuringComputerUse = false" in shell
    # Existing M1 shell modules must stay untouched by the L4 addition.
    m1_keyboard = _read(PIPAPP_ROOT / "Windows" / "KeyboardLadder.swift")
    assert "Side Tools (L4) arrive in M5" in m1_keyboard


def test_xctests_assert_isolation_memory_fallback_and_locked_envelope() -> None:
    tests = _read(TESTS_ROOT / "L4AgentWorkbenchTests.swift")
    for token in (
        "XCTAssertFalse(L4Isolation.liveActuatorAvailable)",
        "L4DesktopDispatchGuard.reject",
        "L4L0L2Snapshot(ladder: ladder)",
        "autoOpensDuringComputerUse",
        ".unavailable(let notice)",
        "M5·2 registers MemoryView",
        ".alreadyRegistered(.memory)",
        "safetyEnvelopeLocked",
        "baselineIntact",
        "executionMode",
        "alignedBySubgoal",
    ):
        assert token in tests, f"L4 XCTests do not exercise {token}"
