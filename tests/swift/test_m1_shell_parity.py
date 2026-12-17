"""Structural and contract checks for the M1·1 macOS SwiftUI shell.

Swift is not available on this Linux host, so this suite proves the parts of the
shell that can be checked statically: SwiftPM composition, required modules and
tests, countable L0/L1 budgets, the keyboard ladder, ApprovalGrant binding, frozen
IPC message coverage, and replay-fixture CodingKeys. Behavioural Swift coverage lives
in ``app/Tests/PipAppTests`` and is run by ``swift test`` on macOS (unverified here).

These tests read source and goldens only. They never capture a screen, request a
macOS permission, call a model, or post desktop input.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pip_core.ipc.envelope import MessageType
from pip_core.replay.fixtures import REPLAY_FIXTURE_VERSION
from pip_core.schemas.goldens import repo_root

APP_ROOT = repo_root() / "app"
PIPAPP_ROOT = APP_ROOT / "PipApp"
SHELL_ROOT = PIPAPP_ROOT
TESTS_ROOT = APP_ROOT / "Tests" / "PipAppTests"
PACKAGE_FILE = APP_ROOT / "Package.swift"
REPLAY_FIXTURE = repo_root() / "tests" / "store" / "goldens" / "replay_fixture.json"
REPLAY_FIXTURE_PRODUCER = repo_root() / "engine" / "pip_core" / "replay" / "fixtures.py"

REQUIRED_SOURCES = {
    "Theme/PipTheme.swift": SHELL_ROOT / "Theme" / "PipTheme.swift",
    "Theme/PipTheme+SwiftUI.swift": SHELL_ROOT / "Theme" / "PipTheme+SwiftUI.swift",
    "Windows/FloatingBarPanel.swift": SHELL_ROOT / "Windows" / "FloatingBarPanel.swift",
    "Windows/CaptureExclusionRegistry.swift": (
        SHELL_ROOT / "Windows" / "CaptureExclusionRegistry.swift"
    ),
    "Windows/AutoDodgeGeometry.swift": SHELL_ROOT / "Windows" / "AutoDodgeGeometry.swift",
    "Windows/KeyboardLadder.swift": SHELL_ROOT / "Windows" / "KeyboardLadder.swift",
    "L0Bar/L0ElementAudit.swift": SHELL_ROOT / "L0Bar" / "L0ElementAudit.swift",
    "L0Bar/ApprovalGrantMinting.swift": (
        SHELL_ROOT / "L0Bar" / "ApprovalGrantMinting.swift"
    ),
    "L0Bar/PipShellState.swift": SHELL_ROOT / "L0Bar" / "PipShellState.swift",
    "L0Bar/L0MinimalBarView.swift": SHELL_ROOT / "L0Bar" / "L0MinimalBarView.swift",
    "L1Popover/L1QuickControls.swift": SHELL_ROOT / "L1Popover" / "L1QuickControls.swift",
    "L2Drawer/L2StepDrawer.swift": SHELL_ROOT / "L2Drawer" / "L2StepDrawer.swift",
    "IPCClient/PipIPCClient.swift": SHELL_ROOT / "IPCClient" / "PipIPCClient.swift",
    "IPCClient/ReplayFeedAdapter.swift": SHELL_ROOT / "IPCClient" / "ReplayFeedAdapter.swift",
    "IPCClient/StableDigest.swift": SHELL_ROOT / "IPCClient" / "StableDigest.swift",
    "Main/main.swift": SHELL_ROOT / "Main" / "main.swift",
    "Main/PipShellCoordinator.swift": SHELL_ROOT / "Main" / "PipShellCoordinator.swift",
}

REQUIRED_TEST_FUNCTIONS = {
    "testIdleRendersAtMostThreeInteractiveElements",
    "testRunningRendersAtMostFourInteractiveElements",
    "testApprovalGrantBindsTargetPayloadAndIdentity",
    "testChangingTheDisplayedPayloadChangesTheFingerprintAndInvalidatesTheGrant",
    "testQuickControlsHaveFiveRowsAndTwoQuietLinks",
    "testSideToolsExplainsWhyItCannotOpenYet",
    "testEscapePeelsL2ToL1ToL0PreservingSelectionAndPause",
    "testStopWorksWhileTheL2DrawerIsFocused",
    "testAutoDodgeFlipsEdgeWhenTargetIntersectsBar",
    "testReplayFeedDecodesM03Fixture",
    "testPrunedFrameDecodesAsExplicitUnavailableEvidenceWithoutArtifact",
    "testPipThemeBodyContrastMeetsMinimum",
    "testRecordingDepthIsNotASixthRow",
    "testProviderSummaryNeverLeaksIntoTheRawReasoningField",
}


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required file {path}"
    return path.read_text(encoding="utf-8")


def _shell_sources() -> str:
    chunks = [_read(path) for path in sorted(SHELL_ROOT.rglob("*.swift"))]
    assert chunks, "no shell Swift sources found"
    return "\n".join(chunks)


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


def _enum_cases(source: str, name: str) -> dict[str, str]:
    match = re.search(rf"public enum {name}:[^{{]*\{{", source)
    assert match is not None, f"missing Swift enum {name}"
    body = _extract_block(source, match.end() - 1)
    cases: dict[str, str] = {}
    for line in body.splitlines():
        case_match = re.match(r"\s*case (\w+)(?: = \"([^\"]+)\")?\s*$", line)
        if case_match is None:
            continue
        case_name = case_match.group(1)
        cases[case_name] = case_match.group(2) or case_name
    assert cases, f"Swift enum {name} declares no cases"
    return cases


def _coding_keys(source: str, struct_name: str) -> set[str]:
    match = re.search(rf"public struct {struct_name}: Decodable, Equatable \{{", source)
    assert match is not None, f"missing replay record {struct_name}"
    coding_index = source.find("enum CodingKeys", match.end())
    assert coding_index > 0, f"{struct_name} has no CodingKeys"
    brace_index = source.find("{", coding_index)
    body = _extract_block(source, brace_index)
    keys: set[str] = set()
    for line in body.splitlines():
        case_match = re.match(r"\s*case (.+?)\s*$", line)
        if case_match is None:
            continue
        declaration = case_match.group(1)
        if ' = "' in declaration:
            _, _, raw_value = declaration.partition(' = "')
            keys.add(raw_value.rstrip('"'))
        else:
            keys.update(part.strip() for part in declaration.split(","))
    assert keys, f"{struct_name} CodingKeys is empty"
    return keys


def test_package_manifest_composes_schema_shell_and_app_targets() -> None:
    source = _read(PACKAGE_FILE)
    assert "swift-tools-version: 5.9" in source
    assert "platforms: [.macOS(.v14)]" in source
    for target in ("PipSchema", "PipShell", "PipApp", "PipSchemaTests", "PipAppTests"):
        assert f'name: "{target}"' in source, f"missing SwiftPM target {target}"
    assert 'name: "PipSchema",\n            path: "PipApp/Schemas"' in source
    assert 'name: "PipShell",\n            dependencies: ["PipSchema"],' in source
    assert 'path: "PipApp",\n            exclude: ["Schemas", "Main"]' in source
    assert 'name: "PipApp",\n            dependencies: ["PipSchema", "PipShell"],' in source
    assert 'path: "PipApp/Main"' in source
    assert 'path: "Tests/PipSchemaTests"' in source
    assert 'path: "Tests/PipAppTests"' in source
    for relative in ("PipApp/Schemas", "PipApp/Main", "Tests/PipSchemaTests", "Tests/PipAppTests"):
        assert (APP_ROOT / relative).is_dir(), f"declared SwiftPM path {relative} is missing"


def test_required_m1_shell_modules_and_swift_tests_exist() -> None:
    for label, path in REQUIRED_SOURCES.items():
        assert path.is_file(), f"missing required M1·1 module {label}"
    test_files = sorted(TESTS_ROOT.glob("*.swift"))
    assert test_files, "no PipAppTests sources found"
    combined = "\n".join(_read(path) for path in test_files)
    missing = sorted(name for name in REQUIRED_TEST_FUNCTIONS if name not in combined)
    assert not missing, f"missing Swift acceptance tests: {missing}"
    test_count = len(re.findall(r"func test\w+\(", combined))
    assert test_count >= 40, f"expected at least 40 PipApp tests, found {test_count}"
    assert "#filePath" in combined, "replay tests must resolve the golden via #filePath"
    assert "replay_fixture.json" in _read(SHELL_ROOT / "IPCClient" / "ReplayFeedAdapter.swift")
    main_source = _read(SHELL_ROOT / "Main" / "main.swift")
    assert "--verify-goldens" in main_source, "the M0·1 golden verification entry point was lost"
    assert "GoldenCatalog.verify" in main_source
    # Chat·5 cut the default launch path over to the Agentic Chat app, so `main.swift`
    # now dispatches to `PipChatAppMain`. The M1 floating-shell entry point is kept
    # compiled but dormant (never reached from `main.swift`), which is what the
    # "keep historical modules dormant" boundary in AGENTS.md promises.
    assert "PipChatAppMain.run()" in main_source
    assert "PipAppMain.run()" not in main_source
    shell_entry = _read(SHELL_ROOT / "Main" / "PipShellCoordinator.swift")
    assert "public enum PipAppMain" in shell_entry, "the dormant M1 shell entry point was lost"
    assert "public static func run() -> Never" in shell_entry


def test_l0_interactive_budget_is_countable_and_capped() -> None:
    source = _read(SHELL_ROOT / "L0Bar" / "L0ElementAudit.swift")
    budgets = {
        name: int(value)
        for name, value in re.findall(
            r"public static let (\w+ElementBudget) = (\d+)", source
        )
    }
    assert budgets == {
        "idleElementBudget": 3,
        "runningElementBudget": 4,
        "pausedElementBudget": 4,
        "approvalRequiredElementBudget": 3,
        "terminalElementBudget": 2,
    }, budgets

    visible_start = source.index("public static let visibleElements")
    required_start = source.index("public static let requiredElements")
    visible_block = source[visible_start:required_start]
    visible = {
        phase: re.findall(r"\.(\w+)", elements)
        for phase, elements in re.findall(r"\.(\w+): \[([^\]]*)\]", visible_block)
    }
    assert visible["idle"] == ["goalField", "profilePill", "startButton"]
    assert visible["running"] == [
        "statusStepChip",
        "pauseButton",
        "stopButton",
        "takeOverButton",
    ]
    assert set(visible["approvalRequired"]) == {
        "allowOnceButton",
        "denyButton",
        "expandDetailButton",
    }
    assert visible["paused"] == [
        "stepButton",
        "resumeButton",
        "takeOverButton",
        "inspectButton",
    ]
    assert visible["completed"] == ["inspectButton", "newGoalButton"]
    assert visible["stopped"] == ["inspectButton", "newGoalButton"]
    assert len(visible["idle"]) <= budgets["idleElementBudget"] == 3
    assert len(visible["running"]) <= budgets["runningElementBudget"] == 4
    for phase, elements in visible.items():
        assert len(set(elements)) == len(elements), f"{phase} repeats a control"
    assert "stopButton" in visible["running"]


def test_l0_and_l1_never_expose_forbidden_advanced_surfaces() -> None:
    forbidden_enum = _enum_cases(
        _read(SHELL_ROOT / "L0Bar" / "L0ElementAudit.swift"), "L0ForbiddenSurface"
    )
    assert set(forbidden_enum.values()) == {
        "graph",
        "raw_prompt",
        "token_counter",
        "layer_slider",
        "rsi_control",
        "advanced_knob",
        "tensor_plot",
    }
    for directory in ("L0Bar", "L1Popover"):
        for path in sorted((SHELL_ROOT / directory).glob("*.swift")):
            source = _read(path)
            for forbidden in ("Chart(", "Slider(", "TextEditor(", "GraphView("):
                assert forbidden not in source, f"{path.name} exposes {forbidden}"
    # L0 contains exactly one text field: the Idle goal input.
    assert _read(SHELL_ROOT / "L0Bar" / "L0MinimalBarView.swift").count("TextField(") == 1


def test_l1_quick_rows_are_exactly_five_plus_two_links() -> None:
    source = _read(SHELL_ROOT / "L1Popover" / "L1QuickControls.swift")
    rows = _enum_cases(source, "L1QuickRow")
    assert list(rows) == [
        "profile",
        "mode",
        "perception",
        "reasoningEffort",
        "actionBudget",
    ]
    assert len(rows) == 5
    links = _enum_cases(source, "L1DeepLink")
    assert list(links) == ["timelineL2", "sideToolsL4"]
    assert len(links) == 2
    assert "recordingDepth" not in rows
    assert "recording_depth" not in rows.values()
    assert "maximumRows = 5" in source
    assert "maximumQuietLinks = 2" in source
    assert "sideToolsUnavailableReason" in source
    assert "M5" in source
    assert "Side Tools (L4)" in source
    assert "Recording depth lives on the L2 status control." in source


def test_keyboard_ladder_covers_shortcuts_and_escape_order() -> None:
    source = _read(SHELL_ROOT / "Windows" / "KeyboardLadder.swift")
    for chord in ("⌘,", "⌘K", "⌘I", "⌘⇧I", "⌘⇧L", "⌘.", "Esc"):
        assert chord in source, f"missing documented chord {chord}"
    assert re.search(
        r"escapeDepthBacktrack:\s*\[PipDepth\]\s*=\s*\[\.l3,\s*\.l2,\s*\.l1,\s*\.l0\]",
        source,
    )
    assert re.search(r"case \.l2:\s*\n\s*return change\(to: \.l1", source)
    assert re.search(r"case \.l1:\s*\n\s*return change\(to: \.l0", source)
    assert re.search(r"case \.stop:\s*\n\s*lastNotice", source)
    assert "return .stopRequested" in source
    assert "Side Tools (L4) arrive in M5" in source
    assert "escapeKeyCode: UInt16 = 53" in source
    assert "keyCode == escapeKeyCode" in source
    # Every shortcut exception must preserve `selectedStepId` and `isPaused`.
    assert "preserveContext" in source
    for key in (
        "selectedStepId",
        "isPaused",
        "toggleQuickControls",
        "openStepDrawer",
        "openStageTuning",
        "openSideTools",
    ):
        assert key in source
    coordinator = _read(SHELL_ROOT / "Main" / "PipShellCoordinator.swift")
    assert "windowDidResignKey" in coordinator
    assert "beginDeliberateUIFocus" in coordinator
    assert "L1/L2 dismiss on an outside click" in coordinator
    l1_source = _read(SHELL_ROOT / "L1Popover" / "L1QuickControls.swift")
    assert "menuStyle(.borderlessButton)" in l1_source
    root_view = _read(SHELL_ROOT / "L0Bar" / "L0MinimalBarView.swift")
    assert "onExitCommand" in root_view
    assert "store.send(.escape)" in root_view


def test_approval_grant_minting_binds_every_identity_field_without_boolean() -> None:
    source = _read(SHELL_ROOT / "L0Bar" / "ApprovalGrantMinting.swift")
    assert "-> ApprovalGrant" in source
    assert "func mintGrant" in source
    assert "policyDidNotAsk" in source
    assert "case allowOnce(ApprovalGrant)" in source
    assert "-> Bool" not in source
    for wire_key in (
        '"grant_id"',
        '"proposal_id"',
        '"observation_id"',
        '"observation_hash"',
        '"session_id"',
        '"generation"',
        '"bound_target_hash"',
        '"bound_payload_hash"',
        '"scope"',
        '"granted_at_ms"',
        '"expires_at_ms"',
        '"displayed_content_fingerprint"',
        '"dispatch_id"',
        '"origin_trust"',
    ):
        assert wire_key in source, f"ApprovalGrant wire key {wire_key} is not bound"
    assert "PipDigest.sha256Hex([schemaVersion, destination, payload])" in source
    assert "func allowOnce(" in source
    assert ".allowOnce(decision)" in _read(
        SHELL_ROOT / "L0Bar" / "L0MinimalBarView.swift"
    )


def test_l0_renders_exact_destination_payload_hashes_and_schema_version() -> None:
    source = _read(SHELL_ROOT / "L0Bar" / "L0MinimalBarView.swift")
    for token in (
        "presentation.destination",
        "presentation.payload",
        "presentation.boundTargetHash",
        "presentation.boundPayloadHash",
        "presentation.schemaVersion",
        "presentation.ruleSummary",
        "presentation.safeDetail",
        "Show exact detail",
        "Allow Once",
        "Deny",
    ):
        assert token in source, f"L0 approval view omits {token}"
    assert "SwiftUI" in source
    assert "LinearGradient" not in source


def test_ipc_client_speaks_every_frozen_message_type() -> None:
    source = _read(SHELL_ROOT / "IPCClient" / "PipIPCClient.swift")
    messages = _enum_cases(source, "PipIPCMessage")
    expected = {member.value for member in MessageType}
    assert set(messages.values()) == expected, (
        f"IPC message mismatch: missing={sorted(expected - set(messages.values()))} "
        f"unknown={sorted(set(messages.values()) - expected)}"
    )
    assert "headerBytes = 4" in source
    assert "maximumFrameBytes = SchemaV1.maxFrameBytes" in source
    assert "UInt32" in source
    for method in (
        "func hello(",
        "func predict(",
        "func subscribe(",
        "func prepareDispatch(",
        "func queryIntent(",
        "func cancel(",
    ):
        assert method in source, f"IPC client lacks {method}"
    for expectation in (
        "expect: .capabilities",
        "expect: .result",
        "expect: .events",
        "expect: .ack",
        "expect: .intentStatus",
    ):
        assert expectation in source, f"IPC client lacks {expectation}"
    assert "reply.seq > lastServerSequence" in source
    assert "staleBootId" in source and "staleSessionId" in source
    assert "ErrorPayload" in source and ".protocolError" in source
    assert "AF_UNIX" in source
    assert "sessionNotNegotiated" in source


def test_replay_feed_adapter_coding_keys_match_m03_fixture() -> None:
    fixture = json.loads(_read(REPLAY_FIXTURE))
    assert fixture["fixture_version"] == REPLAY_FIXTURE_VERSION
    source = _read(SHELL_ROOT / "IPCClient" / "ReplayFeedAdapter.swift")
    expected = {
        "PipReplayFixture": set(fixture),
        "PipReplayRunRecord": set(fixture["run"]),
        "PipReplayStepRecord": set(fixture["steps"][0]),
        "PipReplayEventRecord": set(fixture["events"][0]),
        "PipReplayFrameRecord": set(fixture["frames"][0]),
        "PipReplayCounts": set(fixture["counts"]),
    }
    producer = _read(REPLAY_FIXTURE_PRODUCER)
    artifact_keys = {"artifact_id", "sha256", "size_bytes", "media_type"}
    unresolved_keys = {
        "intent_id",
        "dispatch_id",
        "step_id",
        "generation",
        "action_type",
        "redacted",
        "absent_reason",
    }
    for key in artifact_keys | unresolved_keys:
        assert f'"{key}"' in producer, f"fixtures.py no longer produces {key}"
    expected["PipReplayArtifactRecord"] = artifact_keys
    expected["PipReplayUnresolvedIntentRecord"] = unresolved_keys

    for struct_name, expected_keys in expected.items():
        actual = _coding_keys(source, struct_name)
        assert actual == expected_keys, (
            f"{struct_name} CodingKeys differ: missing={sorted(expected_keys - actual)} "
            f"extra={sorted(actual - expected_keys)}"
        )
    assert "supportedFixtureVersion = \"1.0\"" in source
    assert "frameMissingEvidence" in source
    assert "frameHasArtifactAndAbsence" in source
    assert "inconsistentCounts" in source
    assert "public let absentReason: AbsentReason?" in source
    assert "public let artifact: PipReplayArtifactRecord?" in source
    assert "tests" in source and "store" in source and "goldens" in source


def test_swift_tests_cover_the_acceptance_behaviours() -> None:
    tests = "\n".join(_read(path) for path in sorted(TESTS_ROOT.glob("*.swift")))
    for name in REQUIRED_TEST_FUNCTIONS:
        assert name in tests, f"missing Swift test {name}"
    for behaviour in (
        "L0ElementAudit.audit(.idle)",
        "L0ElementAudit.audit(.running)",
        "ApprovalGrantMinter.allowOnce",
        "L1QuickRow.allCases.count, 5",
        "L1DeepLink.allCases.count, 2",
        "PipBarGeometry.dodge",
        "ReplayFeedAdapter.loadGolden",
        "contrastAudit",
        "PipShellReducer.reduce(&state, .escape",
    ):
        assert behaviour in tests, f"Swift tests do not exercise {behaviour}"


def test_theme_documents_contrast_scaling_and_reduced_motion() -> None:
    theme = _read(SHELL_ROOT / "Theme" / "PipTheme.swift")
    bridge = _read(SHELL_ROOT / "Theme" / "PipTheme+SwiftUI.swift")
    combined = theme + "\n" + bridge
    assert "minimumBodyContrast = 4.5" in theme
    for hex_token in ("#F5F3EC", "#FFFEFA", "#20231F", "#5A605B", "#A53C12"):
        assert hex_token in theme
    for hex_token in ("#171A19", "#222625", "#F5F3EC", "#B3BBB4", "#FF995E"):
        assert hex_token in theme
    assert "contrastRatio" in theme and "relativeLuminance" in theme
    assert "accessibilityReduceMotion" in bridge
    assert "DynamicTypeSize" in bridge
    assert "monospacedDigit" in bridge
    assert "PipMotion" in theme
    assert "quickSeconds = 0.12" in theme
    assert "standardSeconds = 0.16" in theme
    assert "depthSeconds = 0.18" in theme
    assert "pointSize(role: .body" in theme or "case .body: return 15.0" in theme
    assert "case .metadata: return 12.5" in theme
    assert "usesNonColorStatusCues" in combined


def _relative_luminance(hex_color: str) -> float:
    def linear(channel: float) -> float:
        return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4

    red, green, blue = (
        int(hex_color[index : index + 2], 16) / 255 for index in (1, 3, 5)
    )
    return 0.2126 * linear(red) + 0.7152 * linear(green) + 0.0722 * linear(blue)


def _contrast_ratio(first: str, second: str) -> float:
    first_luminance = _relative_luminance(first)
    second_luminance = _relative_luminance(second)
    lighter = max(first_luminance, second_luminance)
    darker = min(first_luminance, second_luminance)
    return (lighter + 0.05) / (darker + 0.05)


def _palette_tokens(source: str, name: str) -> dict[str, str]:
    start = source.index(f"public static let {name} = PipPaletteTokens(")
    end = source.index("\n    )", start)
    block = source[start:end]
    tokens = {
        token: hex_color
        for token, hex_color in re.findall(
            r'(\w+): PipColor\(hex: "(#[0-9A-Fa-f]{6})"', block
        )
    }
    assert tokens, f"no {name} palette tokens parsed"
    return tokens


def test_theme_palette_tokens_really_meet_4_5_to_1_contrast() -> None:
    theme = _read(SHELL_ROOT / "Theme" / "PipTheme.swift")
    for palette_name in ("light", "dark"):
        tokens = _palette_tokens(theme, palette_name)
        pairs = {
            "ink on panel": (tokens["ink"], tokens["panel"]),
            "ink on canvas": (tokens["ink"], tokens["canvas"]),
            "muted on panel": (tokens["muted"], tokens["panel"]),
            "accent on panel": (tokens["accent"], tokens["panel"]),
            "accent label on accent": (tokens["accentInk"], tokens["accent"]),
        }
        for usage, (foreground, background) in pairs.items():
            ratio = _contrast_ratio(foreground, background)
            assert ratio >= 4.5, f"{palette_name} / {usage} is only {ratio:.2f}:1"


def test_capture_exclusion_is_registration_and_geometry_only_until_m31() -> None:
    source = _read(SHELL_ROOT / "Windows" / "CaptureExclusionRegistry.swift")
    assert 'pixelProofOwner = "M3·1"' in source
    assert "registration and geometry only" in source
    assert "ScreenCaptureKit" in source
    assert "sharingType = .none" in source
    assert "func snapshot()" in source
    assert "windowNumbers()" in source
    for role in ("l0Bar", "l1Popover", "l2Drawer", "l3Inspector"):
        assert f"case {role}" in source


def test_l2_evidence_honesty_and_provenance_rules() -> None:
    source = _read(SHELL_ROOT / "L2Drawer" / "L2StepDrawer.swift")
    for reason_case in (".pruned", ".redactedByPolicy", ".notExposed", ".missingArtifact"):
        assert f"case {reason_case}:" in source
    assert "cannot be recovered" in source
    assert "impliesRecoverable" in source
    assert "evidence already discarded cannot be reconstructed" in source.lower() or (
        "future steps only" in source.lower()
    )
    for provenance in (
        ".nativeThinking",
        ".promptedCot",
        ".humanEdited",
        ".providerSummarized",
        ".redactedByProvider",
    ):
        assert f"case {provenance}:" in source
    assert "self.rawText = nil" in source
    assert "Provider summary only; raw reasoning is unavailable." in source
    assert "ForEach(PipRecordingDepth.allCases" in source
    assert "ForEach(L2ImageLayer.allCases" in source
    assert "ForEach(L2StageChip.allCases" in source
    assert "Predict Only" in source
    assert "Fork from Step" in source
    assert "Fork / Predict Only" in source
    assert "PipRecordingDepth.futureOnlyNote" in source


def test_floating_panel_is_nonactivating_and_restores_focus_safely() -> None:
    source = _read(SHELL_ROOT / "Windows" / "FloatingBarPanel.swift")
    for token in (
        ".nonactivatingPanel",
        "isFloatingPanel = true",
        ".floating",
        ".canJoinAllSpaces",
        "allowsDeliberateFocus",
        "func beginGoalEditing",
        "func endGoalEditing(restoreTargetFocus:",
        "captureFrontmostApplication",
        "PipFocusRestorationResult",
        "the scoped target process no longer matches",
        "setFrame(placement.frame, display: true, animate:",
    ):
        assert token in source, f"FloatingBarPanel omits {token}"
    # Panel clicks are not a target takeover: target focus returns only on Start.
    assert "guard restoreTargetFocus else" in source
    assert "goal editing ended without a start; target focus was left untouched" in source


def test_replay_fixture_remains_the_m03_consumer_contract() -> None:
    fixture = json.loads(_read(REPLAY_FIXTURE))
    assert fixture["fixture_version"] == REPLAY_FIXTURE_VERSION
    assert fixture["run"]["run_id"] == "run_golden"
    assert fixture["counts"]["frames_absent"] == 1
    frame = fixture["frames"][0]
    assert frame["artifact"] is None
    assert frame["absent_reason"] == "pruned"
    assert frame["detail"].startswith("Minimal recording discarded")
    adapter = _read(SHELL_ROOT / "IPCClient" / "ReplayFeedAdapter.swift")
    assert "fixture_version" in adapter
    assert "frames_absent" in adapter
    assert "unresolved_intents" in adapter
