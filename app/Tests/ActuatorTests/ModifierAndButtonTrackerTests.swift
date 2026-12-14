// Held modifier/button accounting and cleanup-release guarantees, including
// mid-drag and mid-shortcut cancellation.

import XCTest
import CoreGraphics
import PipSchema
@testable import PipShell

final class ModifierAndButtonTrackerTests: XCTestCase {
    private func makeTracker() -> (ModifierAndButtonTracker, RecordingReleasePoster, TestClock) {
        let poster = RecordingReleasePoster()
        let clock = TestClock(1_000)
        let tracker = ModifierAndButtonTracker(poster: poster, clock: { clock.nowMS })
        return (tracker, poster, clock)
    }

    func testMidDragCutoffReleasesTheHeldButtonAndReportsTheAudit() {
        let (tracker, poster, clock) = makeTracker()
        tracker.noteButtonPressed(.left, at: DesktopLocation(x: 120, y: 240))
        tracker.noteCursorLocation(DesktopLocation(x: 180, y: 300))
        clock.advance(4)

        let report = tracker.releaseAllHeldInput(atMS: clock.nowMS)
        XCTAssertEqual(report.buttonsReleased, [.left])
        XCTAssertEqual(report.modifiersReleased, [])
        XCTAssertEqual(report.releaseCount, 1)
        XCTAssertTrue(report.posterBound)
        XCTAssertTrue(report.alreadyPostedTaskEventsAudited)
        XCTAssertEqual(poster.buttons, [.left])
        XCTAssertFalse(tracker.hasHeldPipInput)
        XCTAssertTrue(tracker.pipHeldButtons.isEmpty)
    }

    func testEveryHeldModifierIsReleasedExactlyOnce() {
        let (tracker, poster, clock) = makeTracker()
        for modifier in HeldModifier.allCases {
            tracker.noteModifierPressed(modifier)
        }
        tracker.noteButtonPressed(.middle, at: DesktopLocation(x: 1, y: 2))
        let report = tracker.releaseAllHeldInput(atMS: clock.nowMS)

        XCTAssertEqual(Set(report.modifiersReleased), Set(HeldModifier.allCases))
        XCTAssertEqual(report.buttonsReleased, [.middle])
        XCTAssertEqual(Set(poster.modifiers), Set(HeldModifier.allCases))
        XCTAssertEqual(poster.buttons, [.middle])
        XCTAssertFalse(tracker.hasHeldPipInput)

        let second = tracker.releaseAllHeldInput(atMS: clock.nowMS)
        XCTAssertEqual(second.releaseCount, 0)
        XCTAssertEqual(poster.buttons.count, 1)
    }

    func testBalancedReleaseBeforeCutoffLeavesNothingToPost() {
        let (tracker, poster, clock) = makeTracker()
        tracker.noteModifierPressed(.command)
        tracker.noteModifierReleased(.command)
        tracker.noteButtonPressed(.left, at: DesktopLocation(x: 5, y: 5))
        tracker.noteButtonReleased(.left)

        let report = tracker.releaseAllHeldInput(atMS: clock.nowMS)
        XCTAssertEqual(report.releaseCount, 0)
        XCTAssertTrue(poster.modifiers.isEmpty)
        XCTAssertTrue(poster.buttons.isEmpty)
        XCTAssertFalse(tracker.hasHeldPipInput)
    }

    func testPhysicalInputIsObservedButNeverSynthesizedAsARelease() {
        let (tracker, poster, clock) = makeTracker()
        tracker.observePhysicalModifiers(flags: [.maskShift, .maskCommand])
        tracker.observePhysicalButton(.right, isDown: true, at: DesktopLocation(x: 3, y: 4))

        let report = tracker.releaseAllHeldInput(atMS: clock.nowMS)
        XCTAssertEqual(Set(report.physicalModifiersObservedAtCutoff), [.shift, .command])
        XCTAssertEqual(report.physicalButtonsObservedAtCutoff, [.right])
        XCTAssertEqual(report.releaseCount, 0)
        XCTAssertTrue(poster.modifiers.isEmpty)
        XCTAssertTrue(poster.buttons.isEmpty)
    }

    func testMissingPosterIsReportedHonestlyInsteadOfClaimingReleases() {
        let clock = TestClock(1_000)
        let tracker = ModifierAndButtonTracker(poster: nil, clock: { clock.nowMS })
        tracker.noteModifierPressed(.option)
        let report = tracker.releaseAllHeldInput(atMS: clock.nowMS)
        XCTAssertFalse(report.posterBound)
        XCTAssertEqual(report.releaseCount, 0)
        XCTAssertFalse(tracker.hasHeldPipInput)
    }
}
