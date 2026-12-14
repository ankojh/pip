// Native cutoff latch: atomic inhibition, cleanup releases, generation and the
// guarantee that a hung consumer cannot delay the cutoff.

import XCTest
import PipSchema
@testable import PipShell

final class NativeSafetyControllerTests: XCTestCase {
    private func makeController(
        clock: TestClock,
        notifier: CutoffNotifying? = nil
    ) -> (NativeSafetyController, ModifierAndButtonTracker, RecordingReleasePoster) {
        let poster = RecordingReleasePoster()
        let tracker = ModifierAndButtonTracker(poster: poster, clock: { clock.nowMS })
        let safety = NativeSafetyController(
            heldInputCleanup: tracker,
            notifier: notifier,
            clock: { clock.nowMS }
        )
        return (safety, tracker, poster)
    }

    func testLatchStartsInhibitedAndRequiresAFreshObservationToArm() {
        let clock = TestClock(1_000)
        let (safety, _, _) = makeController(clock: clock)
        XCTAssertTrue(safety.isInhibited)
        XCTAssertFalse(safety.admitTaskEvent())
        XCTAssertFalse(safety.rearm(permissionsValid: false, freshObservation: true))
        XCTAssertTrue(safety.isInhibited)
        XCTAssertFalse(safety.rearm(permissionsValid: true, freshObservation: false))
        XCTAssertTrue(safety.isInhibited)
        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        XCTAssertFalse(safety.isInhibited)
        XCTAssertTrue(safety.admitTaskEvent())
    }

    func testCutoffIsAtomicAndRepeatedTriggersDoNotRepostCleanup() {
        let clock = TestClock(1_000)
        let (safety, tracker, poster) = makeController(clock: clock)
        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))

        tracker.noteModifierPressed(.command)
        tracker.noteButtonPressed(.left, at: DesktopLocation(x: 10, y: 20))
        clock.advance(7)

        let first = safety.inhibit(reason: .userStop, detectedAtMS: 1_000)
        XCTAssertTrue(safety.isInhibited)
        XCTAssertFalse(safety.admitTaskEvent())
        XCTAssertEqual(first.detectionToInhibitMS, 7)
        XCTAssertEqual(first.cleanupReport?.modifiersReleased, [.command])
        XCTAssertEqual(first.cleanupReport?.buttonsReleased, [.left])
        XCTAssertTrue(first.cleanupReport?.alreadyPostedTaskEventsAudited == true)
        XCTAssertEqual(poster.modifiers, [.command])
        XCTAssertEqual(poster.buttons, [.left])
        XCTAssertFalse(tracker.hasHeldPipInput)

        let second = safety.inhibit(reason: .physicalKeyboard, detectedAtMS: 1_010)
        XCTAssertEqual(second.generation, first.generation)
        XCTAssertEqual(poster.modifiers.count, 1, "cleanup releases must not be repeated")
        XCTAssertEqual(poster.buttons.count, 1)
    }

    func testRearmAfterStopIncrementsGenerationAndInvalidatesTheOldRun() {
        let clock = TestClock(1_000)
        let (safety, _, _) = makeController(clock: clock)
        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        let armedGeneration = safety.generation
        safety.inhibit(reason: .emergencyChord, detectedAtMS: clock.nowMS)
        let stoppedGeneration = safety.generation
        XCTAssertGreaterThan(stoppedGeneration, armedGeneration)
        XCTAssertFalse(safety.admitTaskEvent())

        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        XCTAssertGreaterThan(safety.generation, stoppedGeneration)
        XCTAssertTrue(safety.admitTaskEvent())
    }

    func testAHungConsumerCannotDelayTheInhibitOrCleanupInterval() {
        let clock = TestClock(1_000)
        let entered = DispatchSemaphore(value: 0)
        let release = DispatchSemaphore(value: 0)
        let notifier = AsyncCutoffNotifier { _ in
            entered.signal()
            release.wait()
        }
        let (safety, tracker, poster) = makeController(clock: clock, notifier: notifier)
        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        tracker.noteModifierPressed(.shift)

        let finished = expectation(description: "inhibit returned without the consumer")
        DispatchQueue.global().async {
            safety.inhibit(reason: .userStop, detectedAtMS: 1_000)
            finished.fulfill()
        }
        wait(for: [finished], timeout: 1.0)

        XCTAssertEqual(entered.wait(timeout: .now() + 1.0), .success)
        // The notification handler is still blocked; cleanup has already been posted.
        XCTAssertEqual(poster.modifiers, [.shift])
        XCTAssertFalse(tracker.hasHeldPipInput)
        let report = safety.telemetry.report()
        XCTAssertEqual(report.inhibit.sampleCount, 1)
        XCTAssertEqual(report.cleanup.sampleCount, 1)
        release.signal()
    }

    func testPermissionLossAndScreenLockAreDistinctReasons() {
        let clock = TestClock(1_000)
        let (safety, _, _) = makeController(clock: clock)
        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        safety.inhibitPermissionLoss(atMS: clock.nowMS)
        XCTAssertEqual(safety.reason, .permissionRevoked)
        XCTAssertEqual(safety.latestCutoff?.reason, .permissionRevoked)

        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        safety.inhibitScreenLock(atMS: clock.nowMS)
        XCTAssertEqual(safety.reason, .screenLocked)
        XCTAssertTrue(safety.isInhibited)
    }

    func testEndSessionLeavesTheControllerInhibited() {
        let clock = TestClock(1_000)
        let (safety, _, _) = makeController(clock: clock)
        XCTAssertTrue(safety.rearm(permissionsValid: true, freshObservation: true))
        safety.endSession()
        XCTAssertTrue(safety.isInhibited)
        XCTAssertFalse(safety.admitTaskEvent())
    }
}
