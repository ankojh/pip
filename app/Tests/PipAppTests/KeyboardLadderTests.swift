import XCTest
@testable import PipShell

final class KeyboardLadderTests: XCTestCase {
    func testEscapePeelsL2ToL1ToL0PreservingSelectionAndPause() {
        var ladder = PipKeyboardLadder(
            depth: .l2,
            selectedStepId: "step_golden",
            isPaused: true
        )

        XCTAssertEqual(
            ladder.handle(.escape),
            .depthChanged(from: .l2, to: .l1, notice: nil)
        )
        XCTAssertEqual(ladder.selectedStepId, "step_golden")
        XCTAssertTrue(ladder.isPaused)

        XCTAssertEqual(
            ladder.handle(.escape),
            .depthChanged(from: .l1, to: .l0, notice: nil)
        )
        XCTAssertEqual(ladder.selectedStepId, "step_golden")
        XCTAssertTrue(ladder.isPaused)

        XCTAssertEqual(ladder.handle(.escape), .unchanged(.l0, notice: nil))
        XCTAssertEqual(ladder.selectedStepId, "step_golden")
        XCTAssertTrue(ladder.isPaused)
    }

    func testEscapePeelsL3ThroughTheWholeLadder() {
        var ladder = PipKeyboardLadder(depth: .l3)
        XCTAssertEqual(ladder.handle(.escape), .depthChanged(from: .l3, to: .l2, notice: nil))
        XCTAssertEqual(ladder.handle(.escape), .depthChanged(from: .l2, to: .l1, notice: nil))
        XCTAssertEqual(ladder.handle(.escape), .depthChanged(from: .l1, to: .l0, notice: nil))
        XCTAssertEqual(ladder.depth, .l0)
        XCTAssertEqual(PipKeyboardLadder.escapeDepthBacktrack, [.l3, .l2, .l1, .l0])
    }

    func testStopWorksWhileTheL2DrawerIsFocused() {
        var ladder = PipKeyboardLadder(
            depth: .l2,
            selectedStepId: "step_golden",
            isPaused: true
        )
        XCTAssertEqual(ladder.handle(.stop), .stopRequested)
        XCTAssertEqual(ladder.depth, .l2)
        XCTAssertEqual(ladder.selectedStepId, "step_golden")
    }

    func testQuickControlsToggleAndDepthShortcuts() {
        var ladder = PipKeyboardLadder()
        XCTAssertEqual(
            ladder.handle(.toggleQuickControls),
            .depthChanged(from: .l0, to: .l1, notice: nil)
        )
        XCTAssertEqual(
            ladder.handle(.toggleQuickControls),
            .depthChanged(from: .l1, to: .l0, notice: nil)
        )
        XCTAssertEqual(
            ladder.handle(.openStepDrawer),
            .depthChanged(from: .l0, to: .l2, notice: nil)
        )
        if case .depthChanged(let from, let to, let notice) = ladder.handle(.openStageTuning) {
            XCTAssertEqual(from, .l2)
            XCTAssertEqual(to, .l3)
            XCTAssertEqual(notice, PipKeyboardLadder.stageTuningNotice)
        } else {
            XCTFail("Command-Shift-I must open the L3 container")
        }
    }

    func testSideToolsShortcutReturnsAnUnavailableNoticeInsteadOfOpeningL4() {
        var ladder = PipKeyboardLadder(depth: .l2)
        guard case .unavailable(let surface, let reason) = ladder.handle(.openSideTools) else {
            return XCTFail("Command-Shift-L must not change depth")
        }
        XCTAssertEqual(surface, "Side Tools (L4)")
        XCTAssertTrue(reason.contains("M5"))
        XCTAssertEqual(ladder.depth, .l2)
    }

    func testShortcutRouterCoversEveryChord() {
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: ",", command: true)),
            .toggleQuickControls
        )
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: "k", command: true)),
            .toggleQuickControls
        )
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: "i", command: true)),
            .openStepDrawer
        )
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: "i", command: true, shift: true)),
            .openStageTuning
        )
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: "l", command: true, shift: true)),
            .openSideTools
        )
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: ".", command: true)),
            .stop
        )
        XCTAssertEqual(
            PipShortcutRouter.shortcut(for: PipKeyChord(key: "", keyCode: 53)),
            .escape
        )
        XCTAssertNil(PipShortcutRouter.shortcut(for: PipKeyChord(key: "q", command: true)))
    }

    func testShortcutDescriptionsNameEveryDocumentedChord() {
        XCTAssertEqual(PipShortcut.toggleQuickControls.chords, ["⌘,", "⌘K"])
        XCTAssertEqual(PipShortcut.openStepDrawer.chords, ["⌘I"])
        XCTAssertEqual(PipShortcut.openStageTuning.chords, ["⌘⇧I"])
        XCTAssertEqual(PipShortcut.openSideTools.chords, ["⌘⇧L"])
        XCTAssertEqual(PipShortcut.stop.chords, ["⌘."])
        XCTAssertEqual(PipShortcut.escape.chords, ["Esc"])
    }
}
