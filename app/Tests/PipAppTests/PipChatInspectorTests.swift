// Pip v2 · Chat·4 inspector tests.
//
// Covers the pure, testable surfaces of the four panes: metrics formatting
// (absent values render "—", never fabricated numbers), settings validation,
// the reasoning turn selection rule, the Deep Labs catalog → `L4WorkbenchTab`
// mapping and its non-mutating open seam, the ⌘1–⌘4 shortcut mapping, and the
// pop-out window lifecycle (weakly tracked, no retained dead windows). No
// Python process, permission, Keychain entry or live account is involved.

import AppKit
import Foundation
import PipShell
import SwiftUI
import XCTest

@MainActor
final class PipChatInspectorTests: XCTestCase {
    // MARK: - Metrics formatting

    func testTokensPerSecondIsDashedWhenAnyInputIsMissing() {
        XCTAssertEqual(ChatMetricsFormatting.tokensPerSecond(completionTokens: nil, totalMs: nil), "—")
        XCTAssertEqual(ChatMetricsFormatting.tokensPerSecond(completionTokens: 10, totalMs: nil), "—")
        XCTAssertEqual(ChatMetricsFormatting.tokensPerSecond(completionTokens: nil, totalMs: 1000), "—")
        XCTAssertEqual(ChatMetricsFormatting.tokensPerSecond(completionTokens: 10, totalMs: 0), "—")
    }

    func testTokensPerSecondComputesFromCompletionTokensAndTotalTime() {
        XCTAssertEqual(
            ChatMetricsFormatting.tokensPerSecond(completionTokens: 100, totalMs: 2_000),
            "50.0"
        )
    }

    func testTokenCountIsDashedWhenAbsent() {
        XCTAssertEqual(ChatMetricsFormatting.tokenCount(nil), "—")
        XCTAssertEqual(ChatMetricsFormatting.tokenCount(284), "284")
    }

    func testDurationIsDashedWhenAbsent() {
        XCTAssertEqual(ChatTimeFormat.duration(ms: nil), "—")
    }

    // MARK: - Settings validation

    func testValidLocalConfigHasNoProblems() {
        let result = ChatSettingsValidation.validate(
            ChatRuntimeConfig(
                providerPreset: .localOllama,
                baseUrl: "http://127.0.0.1:11434/v1",
                allowRemote: false,
                defaultModel: "gemma:12b",
                reasoningEffort: .off,
                temperature: 0.7,
                topP: 1.0,
                maxTokens: 1024,
                maxSteps: 8,
                systemPrompt: ""
            )
        )
        XCTAssertTrue(result.isValid)
        XCTAssertTrue(result.problems.isEmpty)
    }

    func testRemoteProviderRequiresExplicitAllowRemote() {
        let config = ChatRuntimeConfig(
            providerPreset: .remoteOpenAICompatible,
            baseUrl: "https://api.openai.com/v1",
            allowRemote: false,
            defaultModel: "gpt-x"
        )
        let problems = ChatSettingsValidation.validate(config).problems
        XCTAssertTrue(problems.contains { $0.contains("Allow Remote") })
    }

    func testRemoteProviderRequiresHTTPS() {
        let config = ChatRuntimeConfig(
            providerPreset: .remoteOpenAICompatible,
            baseUrl: "http://api.openai.com/v1",
            allowRemote: true,
            defaultModel: "gpt-x"
        )
        let problems = ChatSettingsValidation.validate(config).problems
        XCTAssertTrue(problems.contains { $0.contains("https") })
    }

    func testRemoteHTTPSWithOptInIsValid() {
        let config = ChatRuntimeConfig(
            providerPreset: .remoteOpenAICompatible,
            baseUrl: "https://api.deepseek.com/v1",
            allowRemote: true,
            defaultModel: "deepseek-chat"
        )
        XCTAssertTrue(ChatSettingsValidation.validate(config).isValid)
    }

    func testOutOfRangeControlsAreReported() {
        let config = ChatRuntimeConfig(
            providerPreset: .localOllama,
            baseUrl: "http://127.0.0.1:11434/v1",
            allowRemote: false,
            defaultModel: "",
            temperature: 2.5,
            topP: 0.05,
            maxTokens: 0,
            maxSteps: 99
        )
        let problems = ChatSettingsValidation.validate(config).problems
        XCTAssertTrue(problems.contains { $0.contains("Temperature") })
        XCTAssertTrue(problems.contains { $0.contains("Top-P") })
        XCTAssertTrue(problems.contains { $0.contains("Max output tokens") })
        XCTAssertTrue(problems.contains { $0.contains("Max agent steps") })
    }

    func testMalformedBaseURLIsReported() {
        let config = ChatRuntimeConfig(
            providerPreset: .localCustom,
            baseUrl: "not-a-url",
            allowRemote: false,
            defaultModel: ""
        )
        let problems = ChatSettingsValidation.validate(config).problems
        XCTAssertTrue(problems.contains { $0.contains("http") })
    }

    // MARK: - Reasoning turn selection

    func testReasoningSelectionPrefersInspectedTurn() {
        let user = turn(id: "u1", role: "user", sequence: 0)
        let first = turn(id: "a1", role: "assistant", sequence: 1)
        let second = turn(id: "a2", role: "assistant", sequence: 2)
        XCTAssertEqual(
            ChatReasoningSelection.resolvedTurn(turns: [user, first, second], inspectedId: "a1")?.id,
            "a1"
        )
    }

    func testReasoningSelectionDefaultsToLatestAssistant() {
        let user = turn(id: "u1", role: "user", sequence: 0)
        let first = turn(id: "a1", role: "assistant", sequence: 1)
        XCTAssertEqual(
            ChatReasoningSelection.resolvedTurn(turns: [user, first], inspectedId: nil)?.id,
            "a1"
        )
    }

    func testReasoningSelectionFallsBackToLastTurnAndEmptyList() {
        let user = turn(id: "u1", role: "user", sequence: 0)
        XCTAssertEqual(
            ChatReasoningSelection.resolvedTurn(turns: [user], inspectedId: nil)?.id,
            "u1"
        )
        // A stale inspected id falls back to the default selection.
        XCTAssertEqual(
            ChatReasoningSelection.resolvedTurn(turns: [user], inspectedId: "missing")?.id,
            "u1"
        )
        XCTAssertNil(ChatReasoningSelection.resolvedTurn(turns: [], inspectedId: nil))
    }

    private func turn(id: String, role: String, sequence: Int) -> ChatTurn {
        ChatTurn(id: id, threadId: "t1", sequence: sequence, role: role, createdAtMs: 1)
    }

    // MARK: - Window size

    func testChatWindowOpensFillingTheVisibleScreen() {
        let visible = NSRect(x: 0, y: 70, width: 1728, height: 1010)
        XCTAssertEqual(PipChatWindowSizing.initialFrame(visibleFrame: visible), visible)
        // A tiny screen still respects the minimum size.
        let tiny = PipChatWindowSizing.initialFrame(visibleFrame: NSRect(x: 0, y: 0, width: 600, height: 400))
        XCTAssertEqual(tiny.size, PipChatWindowSizing.minimumSize)
        // No screen information: fall back to the old default size.
        XCTAssertEqual(PipChatWindowSizing.initialFrame(visibleFrame: nil).size, PipChatWindowSizing.fallbackSize)
    }

    // MARK: - Labs: plain names for every lab

    func testEveryLabHasAPlainNameAndSummary() {
        let titles = L4WorkbenchTab.allCases.map(\.friendlyTitle)
        XCTAssertEqual(Set(titles).count, L4WorkbenchTab.allCases.count)
        for tab in L4WorkbenchTab.allCases {
            XCTAssertFalse(tab.friendlyTitle.isEmpty)
            XCTAssertFalse(tab.friendlySummary.isEmpty)
        }
    }

    // MARK: - Shortcut mapping

    func testInspectorTabShortcutNumbers() {
        XCTAssertEqual(ChatInspectorTab.forShortcutNumber(1), .context)
        XCTAssertEqual(ChatInspectorTab.forShortcutNumber(2), .reasoning)
        XCTAssertEqual(ChatInspectorTab.forShortcutNumber(3), .tools)
        XCTAssertEqual(ChatInspectorTab.forShortcutNumber(4), .settings)
        XCTAssertEqual(ChatInspectorTab.forShortcutNumber(5), .learn)
        XCTAssertEqual(ChatInspectorTab.allCases.map(\.title), ["Context", "Thinking", "Actions", "Settings", "Learn"])
        XCTAssertNil(ChatInspectorTab.forShortcutNumber(0))
        XCTAssertNil(ChatInspectorTab.forShortcutNumber(6))
    }

    // MARK: - Pop-out lifecycle

    func testPopoutClosesCleanlyWithoutRetainingDeadWindows() {
        let store = PipChatStore(transport: nil, secrets: FakeChatSecrets())
        weak var weakController: PopoutPaneWindowController?

        autoreleasepool {
            var controller: PopoutPaneWindowController? = PopoutPaneWindowController(
                store: store,
                tab: .reasoning,
                openWorkbench: nil
            )
            weakController = controller
            XCTAssertNotNil(weakController)
            XCTAssertEqual(controller?.chatTab, .reasoning)
            XCTAssertEqual(PopoutPaneWindowController.livePopoutCount, 1)
            XCTAssertNotNil(controller?.window)
            XCTAssertEqual(controller?.window?.isVisible, false)

            controller?.closePopout()
            controller = nil
        }

        XCTAssertNil(weakController)
        XCTAssertEqual(PopoutPaneWindowController.livePopoutCount, 0)
    }

    func testMultiplePopoutsAreTrackedWeakly() {
        let store = PipChatStore(transport: nil, secrets: FakeChatSecrets())
        autoreleasepool {
            let first = PopoutPaneWindowController(store: store, tab: .tools, openWorkbench: nil)
            let second = PopoutPaneWindowController(store: store, tab: .settings, openWorkbench: nil)
            XCTAssertEqual(PopoutPaneWindowController.livePopoutCount, 2)
            _ = first
            _ = second
        }
        XCTAssertEqual(PopoutPaneWindowController.livePopoutCount, 0)
    }

    func testModelPickerOptionsAlwaysIncludesCustomSelection() {
        XCTAssertEqual(
            ChatModelPickerOptions.options(available: ["a", "b"], selected: ""),
            ["a", "b"]
        )
        XCTAssertEqual(
            ChatModelPickerOptions.options(available: ["a", "b"], selected: "b"),
            ["a", "b"]
        )
        XCTAssertEqual(
            ChatModelPickerOptions.options(available: ["a", "b"], selected: "custom-model"),
            ["custom-model", "a", "b"]
        )
        XCTAssertEqual(
            ChatModelPickerOptions.options(available: [], selected: "custom-model"),
            ["custom-model"]
        )
    }

    func testInWindowLabsModeAndCompactChatRailState() {
        let store = PipChatStore(transport: nil, secrets: FakeChatSecrets())
        XCTAssertNil(store.activeLabsTab)
        XCTAssertTrue(store.isLabsChatRailVisible)

        store.selectInspectorTab(.context)
        XCTAssertTrue(store.isInspectorVisible)

        // Opening a lab transitions into inline Labs mode and dismisses the chat inspector.
        store.openLabs(.reasoning)
        XCTAssertEqual(store.activeLabsTab, .reasoning)
        XCTAssertFalse(store.isInspectorVisible)
        XCTAssertTrue(store.isLabsChatRailVisible)

        // Toggling inspector while in Labs toggles the compact chat companion rail.
        store.toggleInspector()
        XCTAssertFalse(store.isLabsChatRailVisible)
        store.toggleLabsChatRail()
        XCTAssertTrue(store.isLabsChatRailVisible)

        // Switching lab tabs stays in inline Labs mode.
        store.openLabs(.rsi)
        XCTAssertEqual(store.activeLabsTab, .rsi)

        // Toggling Labs off returns cleanly to Chat mode.
        store.toggleLabs()
        XCTAssertNil(store.activeLabsTab)

        // Toggling Labs on again defaults to `.llm`.
        store.toggleLabs()
        XCTAssertEqual(store.activeLabsTab, .llm)

        // Opening an explicit inspector tab leaves Labs mode.
        store.selectInspectorTab(.tools)
        XCTAssertNil(store.activeLabsTab)
        XCTAssertTrue(store.isInspectorVisible)
        XCTAssertEqual(store.inspectorTab, .tools)
    }

    func testLabsChatRailWidthIsClampedToCompactBounds() {
        XCTAssertEqual(
            PipLabsLayoutMetrics.clampedChatRailWidth(120),
            PipLabsLayoutMetrics.minChatRailWidth
        )
        XCTAssertEqual(
            PipLabsLayoutMetrics.clampedChatRailWidth(320),
            320
        )
        XCTAssertEqual(
            PipLabsLayoutMetrics.clampedChatRailWidth(900),
            PipLabsLayoutMetrics.maxChatRailWidth
        )
        // Clamps against available split width so the 480 pt Labs pane is never crowded out.
        XCTAssertEqual(
            PipLabsLayoutMetrics.clampedChatRailWidth(420, availableWidth: 820),
            340
        )
        XCTAssertEqual(
            PipLabsLayoutMetrics.clampedChatRailWidth(420, availableWidth: 1200),
            PipLabsLayoutMetrics.maxChatRailWidth
        )
    }
}

/// A small value snapshot of the chat store's published state used to prove the
/// workbench open seam never mutates it.
private struct PipChatStoreSnapshot: Equatable {
    let threads: [ChatThread]
    let selectedThreadId: String?
    let isStreaming: Bool
    let isSidebarVisible: Bool
    let isInspectorVisible: Bool
    let inspectorTab: ChatInspectorTab
    let inspectedTurnId: String?
    let inspectedToolCallId: String?
    let composerDraft: String
    let lastError: String?

    @MainActor
    init(_ store: PipChatStore) {
        threads = store.threads
        selectedThreadId = store.selectedThreadId
        isStreaming = store.isStreaming
        isSidebarVisible = store.isSidebarVisible
        isInspectorVisible = store.isInspectorVisible
        inspectorTab = store.inspectorTab
        inspectedTurnId = store.inspectedTurnId
        inspectedToolCallId = store.inspectedToolCallId
        composerDraft = store.composerDraft
        lastError = store.lastError
    }
}
