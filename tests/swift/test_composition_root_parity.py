"""Static parity and structural checks for the shipped Swift composition root.

Swift and the macOS SDK are unavailable on this linux-x64 host, so ``swift build``
and ``swift test`` remain unverified. This suite proves the statically checkable
invariants of the H-3 composition root fix:

* ``app/PipApp/Main/PipCompositionRoot.swift`` exists in the ``PipApp`` executable
  target and is wired from ``PipShellCoordinator``;
* every L4 tab (Agent, Compare, Reasoning, LLM, RSI) and the Agent ``memory``
  subview are registered exactly once and both frozen registries are closed;
* every shipped L4 workbench view is reachable from the composition root without
  editing the isolated workbench files;
* Side Tools is presented only on an explicit user action and never auto-opens;
* the native M3 stack (safety latch, mode guard, permissions, pre-dispatch gate,
  HID actuator, takeover tap, capture pipeline and IPC client) is composed
  fail-closed without prompting for macOS permissions on launch;
* coordinator effects for hold, approve, release, emergency stop and deny route to
  the runtime instead of empty M1-era ``break`` stubs;
* all Swift sources under ``app/PipApp`` are structurally sound: balanced braces,
  parentheses and brackets, valid target imports, no new duplicate top-level type
  names, and preserved L4 isolation.

Nothing here compiles Swift, captures a screen, requests a permission, or posts
desktop input.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from pip_core.schemas.goldens import repo_root

APP_ROOT = repo_root() / "app"
PIPAPP_ROOT = APP_ROOT / "PipApp"
MAIN_ROOT = PIPAPP_ROOT / "Main"
COMPOSITION_ROOT = MAIN_ROOT / "PipCompositionRoot.swift"
COORDINATOR = MAIN_ROOT / "PipShellCoordinator.swift"
MAIN_ENTRY = MAIN_ROOT / "main.swift"
PACKAGE_FILE = APP_ROOT / "Package.swift"
L4_ROOT = PIPAPP_ROOT / "L4Workbenches"
SCHEMAS_ROOT = PIPAPP_ROOT / "Schemas"

UNVERIFIED_NOTE = (
    "swift build and swift test require macOS 14+ and remain unverified on linux-x64"
)

ALLOWED_SYSTEM_IMPORTS = {
    "ApplicationServices",
    "AppKit",
    "Carbon",
    "Combine",
    "CoreGraphics",
    "CoreVideo",
    "CryptoKit",
    "Darwin",
    "Dispatch",
    "Foundation",
    "IOKit.hid",
    "os",
    "ScreenCaptureKit",
    "Security",
    "SwiftUI",
    "Vision",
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


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required Swift file {path}"
    return path.read_text(encoding="utf-8")


def _strip_comments_and_strings(source: str) -> str:
    """Remove comments and string literals while preserving newlines."""
    result: list[str] = []
    index = 0
    length = len(source)
    while index < length:
        if source.startswith("//", index):
            index += 2
            while index < length and source[index] != "\n":
                index += 1
            result.append(" ")
            continue
        if source.startswith("/*", index):
            depth = 1
            index += 2
            result.append(" ")
            while index < length and depth:
                if source.startswith("/*", index):
                    depth += 1
                    index += 2
                elif source.startswith("*/", index):
                    depth -= 1
                    index += 2
                else:
                    if source[index] == "\n":
                        result.append("\n")
                    index += 1
            continue
        if source.startswith('"""', index):
            index += 3
            result.append(' "" ')
            while index < length and not source.startswith('"""', index):
                if source[index] == "\\":
                    if index + 1 < length and source[index + 1] == "\n":
                        result.append("\n")
                    index += 2
                else:
                    if source[index] == "\n":
                        result.append("\n")
                    index += 1
            index += 3
            continue
        if source[index] == '"':
            index += 1
            result.append(' "" ')
            while index < length:
                if source[index] == "\\":
                    index += 2
                elif source[index] == '"':
                    index += 1
                    break
                elif source[index] == "\n":
                    break
                else:
                    index += 1
            continue
        result.append(source[index])
        index += 1
    return "".join(result)


def _extract_block(source: str, open_brace: int) -> str:
    depth = 0
    for index in range(open_brace, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace + 1 : index]
    raise AssertionError("unbalanced braces in Swift source")


def _function_body(source: str, signature_fragment: str) -> str:
    index = source.find(signature_fragment)
    assert index >= 0, f"missing function signature {signature_fragment!r}"
    brace = source.find("{", index)
    assert brace >= 0, f"missing body for {signature_fragment!r}"
    return _extract_block(source, brace)


def _class_body(source: str, name: str) -> str:
    match = re.search(rf"\bclass\s+{name}\b[^{{]*\{{", source)
    assert match is not None, f"missing class {name}"
    return _extract_block(source, match.end() - 1)


def _type_body(source: str, name: str) -> str:
    match = re.search(rf"\b(?:struct|class|enum|protocol|actor)\s+{name}\b[^{{]*\{{", source)
    assert match is not None, f"missing type {name}"
    return _extract_block(source, match.end() - 1)


def _case_body(switch_body: str, marker: str) -> str:
    start = switch_body.find(marker)
    assert start >= 0, f"missing switch case {marker!r}"
    block_start = start + len(marker)
    next_case = re.search(r"\n\s*case \.", switch_body[block_start:])
    block_end = block_start + next_case.start() if next_case else len(switch_body)
    return switch_body[block_start:block_end]


def _target_files() -> dict[str, list[Path]]:
    all_files = sorted(PIPAPP_ROOT.rglob("*.swift"))
    schemas = [path for path in all_files if SCHEMAS_ROOT in path.parents]
    main = [path for path in all_files if MAIN_ROOT in path.parents]
    shell = [
        path
        for path in all_files
        if SCHEMAS_ROOT not in path.parents and MAIN_ROOT not in path.parents
    ]
    return {"PipSchema": schemas, "PipShell": shell, "PipApp": main}


def _top_level_declarations(path: Path) -> Iterator[tuple[str, str, tuple[tuple[int, int], ...]]]:
    declaration_re = re.compile(
        r"^\s*(?:@\w+(?:\([^)]*\))?\s*)*"
        r"(?:(?:public|private|internal|fileprivate|open|final|indirect|nonisolated|static)\s+)*"
        r"(struct|class|enum|protocol|actor|typealias)\s+([A-Za-z_]\w*)"
    )
    stripped = _strip_comments_and_strings(path.read_text(encoding="utf-8"))
    depth = 0
    groups = 0
    conditional_stack: list[list[int]] = []
    for line in stripped.splitlines():
        trimmed = line.strip()
        if trimmed.startswith("#if"):
            groups += 1
            conditional_stack.append([groups, 0])
            continue
        if trimmed.startswith("#elseif") or trimmed.startswith("#else"):
            if conditional_stack:
                conditional_stack[-1][1] += 1
            continue
        if trimmed.startswith("#endif"):
            if conditional_stack:
                conditional_stack.pop()
            continue
        if depth == 0:
            match = declaration_re.match(line)
            if match is not None:
                branch_key = tuple(tuple(entry) for entry in conditional_stack)
                yield match.group(2), match.group(1), branch_key
        for character in line:
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1


# MARK: - Composition root existence and wiring


def test_composition_root_exists_in_main_and_is_wired_from_coordinator() -> None:
    assert COMPOSITION_ROOT.is_file(), "PipCompositionRoot.swift must live in Main"
    assert L4_ROOT not in COMPOSITION_ROOT.parents
    root = _read(COMPOSITION_ROOT)
    coordinator = _read(COORDINATOR)
    entry = _read(MAIN_ENTRY)

    assert "swift build" in root and "unverified here" in root.lower()
    assert "unverified on linux-x64" in UNVERIFIED_NOTE

    imports = set(re.findall(r"^import\s+([A-Za-z_][\w.]*)", root, re.MULTILINE))
    assert {"AppKit", "CoreGraphics", "Foundation", "PipSchema", "PipShell", "SwiftUI"} <= imports

    assert "public final class PipCompositionRoot" in root
    assert "public var nativeRuntime: NativeOperatorRuntime" in root
    assert "public let l4TabRegistry: L4WorkbenchRegistry" in root
    assert "public let l4AgentSubviewRegistry: L4AgentSubviewRegistry" in root

    assert "public let compositionRoot: PipCompositionRoot" in coordinator
    assert "PipCompositionRoot(" in coordinator
    assert "captureExclusionRegistry: panelController.exclusionRegistry" in coordinator
    assert "compositionRoot.start()" in coordinator
    assert "compositionRoot.stop()" in coordinator
    assert "PipChatAppMain.run()" in entry
    assert "PipShellCoordinator()" in coordinator


def test_unverified_note_is_recorded_honestly() -> None:
    assert "unverified" in UNVERIFIED_NOTE
    assert "linux-x64" in UNVERIFIED_NOTE
    assert "macOS 14+" in UNVERIFIED_NOTE


# MARK: - Chat·5 entry-point cutover
#
# Source-level evidence only: nothing here opens a window, installs an NSMenu or
# presses a key equivalent, so a green run never means "the shortcut works" — it
# means the cutover's wiring is present and has not silently regressed.


def test_chat_entrypoint_opens_the_chat_window_without_the_native_runtime() -> None:
    coordinator = _read(MAIN_ROOT / "PipChatAppCoordinator.swift")
    entry = _read(MAIN_ENTRY)

    # Standard Dock application lifecycle straight into the chat window.
    assert "public enum PipChatAppMain" in coordinator
    assert "setActivationPolicy(.regular)" in coordinator
    assert "PipChatWindowController(" in coordinator
    assert "controller.presentChat()" in coordinator
    assert "engineManager.start()" in coordinator
    assert "applicationShouldHandleReopen" in coordinator

    # The retired computer-use stack is never built on the chat path: the
    # coordinator reads neither `nativeRuntime` nor the shell coordinator, and
    # teardown stops the runtime only if something else built it.
    stripped = _strip_comments_and_strings(coordinator)
    assert "nativeRuntime" not in stripped
    assert "PipShellCoordinator" not in stripped
    assert "compositionRoot.start()" not in stripped
    assert "backingNativeRuntime?.stop()" in _strip_comments_and_strings(
        _read(COMPOSITION_ROOT)
    )

    # The CLI flags stay window-free and permission-free.
    for flag in ("--verify-goldens", "--print", "--help"):
        assert flag in entry, f"main.swift lost the {flag} CLI flag"
    assert entry.rstrip().endswith("PipChatAppMain.run()")


def test_chat_main_menu_declares_every_required_title_and_shortcut() -> None:
    menu = _read(MAIN_ROOT / "PipAppMenuBuilder.swift")

    for submenu in ("Pip", "File", "Edit", "View", "Model", "Window"):
        assert f'NSMenu(title: "{submenu}")' in menu, f"missing {submenu} menu"

    # title -> key equivalent, as the Chat·5 ticket specifies them.
    required: dict[str, str] = {
        "About Pip": "",
        "Settings…": ",",
        "Quit Pip": "q",
        "New Chat": "n",
        "Open Workspace Folder…": "o",
        "Export Current Chat…": "e",
        "Close Window": "w",
        "Undo": "z",
        "Redo": "Z",
        "Cut": "x",
        "Copy": "c",
        "Paste": "v",
        "Select All": "a",
        "Toggle Sidebar": "s",
        "Toggle Inspector Pane": "i",
        "Reasoning Pane": "1",
        "Tools Pane": "2",
        "Settings Pane": "3",
        "Deep Labs Pane": "4",
        "Pop Out Inspector": "I",
        "Toggle Deep Labs": "L",
        "Minimize": "m",
        "Zoom": "",
        "Bring All to Front": "",
    }
    for title, key in required.items():
        assert f'"{title}"' in menu, f"main menu lost the {title!r} item"
        # The window is bounded so a lazy match cannot borrow the next item's key.
        pattern = (
            rf'(title|withTitle):\s*"{re.escape(title)}",[\s\S]{{0,200}}?'
            rf'(keyEquivalent|key):\s*"{re.escape(key)}"'
        )
        assert re.search(pattern, menu), (
            f"{title!r} must keep key equivalent {key!r}"
        )

    # ⌘⌥S, ⌘⇧I and ⌘⇧L carry explicit modifier masks.
    assert menu.count("modifiers: [.command, .option]") == 1
    assert menu.count("modifiers: [.command, .shift]") == 2

    # Edit routes through the responder chain (no explicit target) so Copy/Paste
    # work inside the composer and the transcript.
    edit_menu = menu[menu.index('NSMenu(title: "Edit")') : menu.index('NSMenu(title: "View")')]
    assert "target: target" not in edit_menu
    for selector in ("cut(_:)", "copy(_:)", "paste(_:)", "selectAll(_:)"):
        assert selector in edit_menu

    # Every non-standard item dispatches to a declared delegate action.
    actions = set(re.findall(r"#selector\(PipChatAppDelegate\.(\w+)\(_:\)\)", menu))
    declared = set(re.findall(r"@objc public func (\w+)\(_ sender: Any\?\)", menu))
    assert actions <= declared, f"menu actions without an implementation: {actions - declared}"
    assert {
        "newChat",
        "openWorkspace",
        "exportChat",
        "openSettings",
        "toggleSidebar",
        "toggleInspector",
        "popOutInspector",
        "openDeepWorkbenches",
        "refreshModels",
        "restartEngine",
    } <= actions


# MARK: - L4 workbench registration


def test_all_l4_tabs_and_memory_subview_are_registered_once_and_frozen() -> None:
    root = _read(COMPOSITION_ROOT)
    stripped = _strip_comments_and_strings(root)
    root_class = _class_body(root, "PipCompositionRoot")
    compose_body = _function_body(root_class, "public func composeL4Workbenches()")
    register_body = _function_body(root_class, "private func registerAllL4Workbenches() throws")
    init_body = _function_body(
        root_class,
        "captureExclusionRegistry: PipCaptureExclusionRegistry = PipCaptureExclusionRegistry()",
    )

    assert "composeL4Workbenches()" in init_body
    assert "registerAllL4Workbenches()" in compose_body
    assert compose_body.index("registerAllL4Workbenches()") < compose_body.index(
        "l4AgentSubviewRegistry.freeze()"
    )
    assert compose_body.index("registerAllL4Workbenches()") < compose_body.index(
        "l4TabRegistry.freeze()"
    )
    assert "didComposeL4" in compose_body

    assert "l4TabRegistry.register(.agent)" in register_body
    assert "CompareTabRegistration.register(in: l4TabRegistry)" in register_body
    assert "ReasoningTabRegistration.register(in: l4TabRegistry)" in register_body
    assert "l4TabRegistry.register(.llm)" in register_body
    assert "l4TabRegistry.register(.rsi)" in register_body
    assert "l4AgentSubviewRegistry.register(.memory)" in register_body
    assert "l4AgentSubviewRegistry.freeze()" in compose_body
    assert "l4TabRegistry.freeze()" in compose_body

    for token in (
        ".agent",
        ".compare",
        ".reasoning",
        ".llm",
        ".rsi",
        ".memory",
    ):
        assert token in register_body, f"composition root does not register {token}"

    # Each registration appears once in the executable composition root; the
    # per-workbench register helpers remain defined in their owning files.
    assert stripped.count("register(.agent)") == 1
    assert stripped.count("CompareTabRegistration.register(in:") == 1
    assert stripped.count("ReasoningTabRegistration.register(in:") == 1
    assert stripped.count("register(.llm)") == 1
    assert stripped.count("register(.rsi)") == 1
    assert stripped.count("register(.memory)") == 1
    assert stripped.count("l4AgentSubviewRegistry.freeze()") == 1
    assert stripped.count("l4TabRegistry.freeze()") == 1


def test_every_shipped_l4_workbench_view_is_reachable_from_composition_root() -> None:
    root = _read(COMPOSITION_ROOT)
    for view in (
        "AgentWorkbenchView",
        "MemoryView",
        "CompareTabRegistration",
        "ReasoningTabRegistration",
        "InternalsLabView",
        "WeightsWorkbenchView",
        "DecoderLabView",
        "NetworkExtensionsView",
        "TrainingLabView",
        "DPOLabView",
        "GRPOLabView",
        "RSIStudioView",
        "RSIPromotionWorkbenchView",
    ):
        assert view in root, f"composition root cannot reach {view}"

    llm_class = _type_body(root, "LLMCompositeWorkbenchView")
    for view in (
        "InternalsLabView(",
        "WeightsWorkbenchView(",
        "DecoderLabView(",
        "NetworkExtensionsView(",
        "TrainingLabView(",
        "DPOLabView(",
        "GRPOLabView(",
    ):
        assert view in llm_class, f"LLM composite is missing {view}"

    rsi_class = _type_body(root, "RSICompositeWorkbenchView")
    assert "RSIStudioView(" in rsi_class
    assert "RSIPromotionWorkbenchView(" in rsi_class


def test_side_tools_window_is_explicit_only_and_never_auto_opens() -> None:
    root = _read(COMPOSITION_ROOT)
    coordinator = _read(COORDINATOR)
    root_class = _class_body(root, "PipCompositionRoot")
    start_body = _function_body(root_class, "public func start()")
    open_body = _function_body(root_class, "public func openSideTools(")
    present_body = _function_body(root_class, "private func presentSideToolsWindow(")
    coordinator_start = _function_body(coordinator, "public func start()")
    coordinator_send = _function_body(coordinator, "public func send(_ action: PipShellAction)")
    coordinator_open = _function_body(coordinator, "public func openSideTools(")

    assert "openSideTools" not in start_body
    assert "openSideTools" not in coordinator_start
    assert "L4WorkbenchShell" in root
    assert "l4Shell.open(tab: tab, from: source, ladder: ladder)" in open_body
    assert "L4WorkbenchWindowController(" in present_body
    assert "L4WorkbenchRootView(" in present_body
    assert "l4TabRegistry: l4TabRegistry" in present_body or "l4TabRegistry" in present_body
    close_body = _function_body(root_class, "public func closeSideTools(")
    assert "l4Shell.close(ladder: ladder)" in close_body

    assert "if case .shortcut(.openSideTools) = action" in coordinator_send
    assert "openSideTools(from: .keyboardShortcut)" in coordinator_send
    assert "compositionRoot.openSideTools(" in coordinator_open
    assert "PipKeyboardLadder(" in coordinator_open

    shell = _read(L4_ROOT / "Shell" / "L4WorkbenchShell.swift")
    assert "autoOpensDuringComputerUse = false" in shell

    launch_body = _function_body(
        coordinator,
        "func applicationDidFinishLaunching(_ notification: Notification)",
    )
    assert "openSideTools" not in launch_body
    assert "PipShellCoordinator()" in launch_body


# MARK: - Native operator stack composition


def test_native_operator_stack_instantiates_every_m3_component_fail_closed() -> None:
    root = _read(COMPOSITION_ROOT)
    runtime_class = _class_body(root, "NativeOperatorRuntime")
    runtime_init = _function_body(
        runtime_class,
        "captureExclusionRegistry: PipCaptureExclusionRegistry = PipCaptureExclusionRegistry()",
    )

    for property_declaration in (
        "public let safety: NativeSafetyController",
        "public let modeGuard: ExecutionModeGuard",
        "public let permissions: PermissionRegistry",
        "public let gate: PreDispatchGate",
        "public let actuator: HIDActuator",
        "public let tap: TakeoverEventTap",
        "public let capturePipeline: PipCapturePipeline",
        "public let ipcClient: PipIPCClient",
    ):
        assert property_declaration in runtime_class, (
            f"NativeOperatorRuntime is missing {property_declaration}"
        )

    for constructor in (
        "NativeSafetyController(",
        "ExecutionModeGuard(",
        "PermissionRegistry(",
        "PreDispatchGate(",
        "HIDActuator(",
        "TakeoverEventTap(",
        "PipCapturePipeline(",
        "PipIPCClient(",
    ):
        assert constructor in runtime_init, f"composition root does not construct {constructor}"
    assert "ScreenCapturePipeline" in root
    assert "ScreenCapturePipeline.swift" in root

    # Fail-closed defaults: observe mode, inhibited safety controller, no connect/hello
    # at launch and no fresh observation pre-armed.
    assert "modeGuard.setMode(.observe)" in runtime_init
    assert "private var freshObservationAvailable = false" in runtime_class
    assert "ipcClient.connect(" not in runtime_class
    assert "ipcClient.hello(" not in runtime_class
    assert "permissionsValid: true" not in runtime_class
    assert "freshObservation: true" not in runtime_class

    resume_body = _function_body(runtime_class, "public func resumeWithFreshObservation() -> Bool")
    assert "permissionSnapshot.canDispatchNativeInput" in resume_body
    assert "tapReady" in resume_body
    assert "freshObservation: hasFresh" in resume_body
    assert "safety.rearm(" in resume_body

    dispatch_body = _function_body(
        runtime_class,
        "_ grant: ApprovalGrant,\n        intent: DispatchIntent,",
    )
    assert "intent.approvalGrant == grant" in dispatch_body
    assert "intent.dispatchId == grant.dispatchId" in dispatch_body
    assert "displayedApprovals.displayedFingerprint" in dispatch_body
    assert "actuator.dispatch(intent, handle: handle, runtime: runtime)" in dispatch_body
    assert "recordDisplayedApproval(" in runtime_class

    # Gate receives the same safety, mode, permissions, tap health and displayed
    # approval registry instances as the runtime.
    for token in (
        "safety: safety",
        "tapHealth: tap",
        "permissions: permissions",
        "modeGuard: modeGuard",
        "displayedContent: displayedApprovals",
    ):
        assert token in runtime_init, f"PreDispatchGate composition is missing {token}"
    assert "HIDActuator" in runtime_init
    assert "focusExpectation: tap" in runtime_init


def test_composition_root_never_requests_macos_permissions_on_launch() -> None:
    root = _strip_comments_and_strings(_read(COMPOSITION_ROOT))
    coordinator = _strip_comments_and_strings(_read(COORDINATOR))
    combined = root + "\n" + coordinator
    for forbidden in (
        "requestAccessibilityIfUserInitiated",
        "requestListenAccessIfUserInitiated",
        "requestUserInitiated",
        "requestAccess()",
        "CGRequestScreenCaptureAccess",
        "IOHIDRequestAccess(",
        "AXIsProcessTrustedWithOptions",
        "IOHIDCheckAccess(",
    ):
        assert forbidden not in combined, (
            f"composition root must never request or prompt for permission via {forbidden}"
        )
    assert "controller.status" in _class_body(
        _read(COMPOSITION_ROOT), "CompositionScreenRecordingStatusProvider"
    )


def test_coordinator_routes_hold_approval_release_and_stop_effects_without_break_stubs() -> None:
    coordinator = _read(COORDINATOR)
    handle_body = _function_body(coordinator, "private func handle(_ effect: PipShellEffect)")

    expected_routes = {
        "case .holdDispatch:": "compositionRoot.nativeRuntime.holdDispatch()",
        "case .resumeDispatchWithFreshObservation:": (
            "compositionRoot.nativeRuntime.resumeWithFreshObservation()"
        ),
        "case .stepOnce:": "compositionRoot.nativeRuntime.stepOnce()",
        "case .releaseHeldInput:": "compositionRoot.nativeRuntime.releaseHeldInput()",
        "case .cancelInFlight:": (
            "compositionRoot.nativeRuntime.emergencyStop(reason: .userStop)"
        ),
        "case .dispatchApproved(let grant):": "compositionRoot.dispatchApproved(grant)",
        "case .denyDispatch:": "compositionRoot.denyPendingDispatch()",
    }
    for marker, expected in expected_routes.items():
        block = _case_body(handle_body, marker)
        assert expected in block, f"{marker} must route to {expected}"
        assert re.search(r"\bbreak\b", block) is None, (
            f"{marker} still has an empty break stub"
        )

    assert "case .holdDispatch, .resumeDispatchWithFreshObservation" not in coordinator
    assert "M1 has no engine/actuator bound" not in coordinator
    assert "releaseHeldInput()" in handle_body
    assert "panelController.endDeliberateUIFocus()" in handle_body


# MARK: - Structural invariants


def test_swift_targets_have_no_duplicate_top_level_type_names() -> None:
    targets = _target_files()
    assert targets["PipShell"] and targets["PipApp"]
    for target_name, paths in targets.items():
        declarations: dict[str, list[tuple[str, tuple[tuple[int, int], ...]]]] = {}
        for path in paths:
            for name, _kind, branch_key in _top_level_declarations(path):
                declarations.setdefault(name, []).append((str(path), branch_key))
        conflicts: list[str] = []
        for name, entries in sorted(declarations.items()):
            if len(entries) < 2:
                continue
            for i in range(len(entries)):
                for j in range(i + 1, len(entries)):
                    first_path, first_branch = entries[i]
                    second_path, second_branch = entries[j]
                    # Same-file #if/#else alternatives are mutually exclusive; any
                    # other duplicate top-level symbol would fail SwiftPM compilation.
                    conditional_alternative = (
                        first_path == second_path and first_branch != second_branch
                    )
                    if not conditional_alternative:
                        conflicts.append(
                            f"{target_name}:{name} in {first_path} and {second_path}"
                        )
        assert not conflicts, "duplicate top-level Swift symbols: " + "; ".join(conflicts)


def test_all_swift_sources_have_balanced_braces_parens_and_brackets() -> None:
    pairs = {"{": "}", "(": ")", "[": "]"}
    closing = {value: key for key, value in pairs.items()}
    for path in sorted(PIPAPP_ROOT.rglob("*.swift")):
        stripped = _strip_comments_and_strings(path.read_text(encoding="utf-8"))
        stack: list[tuple[str, int]] = []
        for index, character in enumerate(stripped):
            if character in pairs:
                stack.append((character, index))
            elif character in closing:
                assert stack, f"{path}: unexpected closing {character!r}"
                open_character, _ = stack.pop()
                assert pairs[open_character] == character, (
                    f"{path}: mismatched {open_character!r} and {character!r}"
                )
        assert not stack, f"{path}: unclosed delimiter {stack[-1][0]!r}"
        for open_character, close_character in pairs.items():
            assert stripped.count(open_character) == stripped.count(close_character), (
                f"{path}: unbalanced {open_character}{close_character} counts"
            )


def test_swiftpm_target_imports_are_valid_and_l4_isolation_is_preserved() -> None:
    package = _read(PACKAGE_FILE)
    assert 'name: "PipShell"' in package
    assert 'exclude: ["Schemas", "Main"]' in package
    assert 'path: "PipApp/Main"' in package

    targets = _target_files()
    local_allowed = {
        "PipSchema": set(),
        "PipShell": {"PipSchema"},
        "PipApp": {"PipSchema", "PipShell"},
    }
    local_modules = {"PipSchema", "PipShell", "PipApp"}
    for target_name, paths in targets.items():
        assert paths, f"target {target_name} has no sources"
        for path in paths:
            source = _read(path)
            imports = set(
                re.findall(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_.]*)\s*$", source, re.MULTILINE)
            )
            if target_name != "PipSchema":
                assert imports, f"{path} has no imports"
            for module in sorted(imports):
                if module in local_modules:
                    assert module in local_allowed[target_name], (
                        f"{path} imports local module {module} not permitted for {target_name}"
                    )
                else:
                    assert module in ALLOWED_SYSTEM_IMPORTS, (
                        f"{path} imports unknown/system module {module}"
                    )
            # Neither library nor executable may import the other as a fake local module.
            if target_name == "PipShell":
                assert "import PipApp" not in source
                assert "import PipShell" not in source
            if target_name == "PipApp":
                assert "import PipShell" in source or path.name == "main.swift"
                if "import AppKit" in source:
                    assert path.name in {
                        "PipShellCoordinator.swift",
                        "PipCompositionRoot.swift",
                        "PipChatAppCoordinator.swift",
                        "PipAppMenuBuilder.swift",
                    }

    for path in sorted(L4_ROOT.rglob("*.swift")):
        relative = path.relative_to(L4_ROOT).as_posix()
        source = _read(path)
        if relative != "Shell/L4WorkbenchShell.swift":
            assert "import AppKit" not in source, f"{relative} must not import AppKit"
        for token in FORBIDDEN_L4_ACTUATION_TOKENS:
            assert token not in source, f"{relative} references forbidden token {token}"
        for module in ("PipActuator", "Capture", "Permissions", "Safety"):
            assert f"import {module}" not in source, f"{relative} imports forbidden module {module}"
        assert "import AppKit" not in source or relative == "Shell/L4WorkbenchShell.swift"

    # M9.1/M9.2 RSI views and the M5.1 registry stay free of cross-boundary
    # registration references; composition happens only in Main.
    for rsi_file in sorted((L4_ROOT / "RSIStudio").rglob("*.swift")):
        source = _read(rsi_file)
        assert "L4WorkbenchRegistry" not in source, f"{rsi_file.name} leaks registry composition"
        assert "try? register(.rsi)" not in source
        assert "registry.register(.rsi)" not in source
    registry = _read(L4_ROOT / "Shell" / "L4TabRegistry.swift")
    assert "RSIStudioView" not in registry
    assert "RSIPromotionWorkbenchView" not in registry
    assert "try? register(.rsi)" not in registry
    assert "try? register(.llm)" not in registry
    assert "try? register(.reasoning)" not in registry
    assert "try? register(.compare)" not in registry
    assert "try? register(.memory)" not in registry
