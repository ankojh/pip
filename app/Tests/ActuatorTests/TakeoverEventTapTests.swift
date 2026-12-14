// Listen-only takeover tap: coarse classification, privacy shape, disabled-tap
// handling and conservative recovery.

import XCTest
import CoreGraphics
import PipSchema
@testable import PipShell

final class RecordingTriggerSink: TakeoverTriggerSink {
    private let lock = NSLock()
    private var _triggers: [TakeoverTrigger] = []

    var triggers: [TakeoverTrigger] {
        lock.lock()
        defer { lock.unlock() }
        return _triggers
    }

    func takeoverTriggered(_ trigger: TakeoverTrigger, detectedAtMS: Int) {
        lock.lock()
        defer { lock.unlock() }
        _triggers.append(trigger)
    }
}

final class FakeTapRecoveryAuthorization: TapRecoveryAuthorization {
    var listenAccess = true
    var canReenable = true

    func listenAccessGranted() -> Bool { listenAccess }
    func canReenableTap() -> Bool { listenAccess && canReenable }
}

final class FakeTapReenabler: TapReenabling {
    var calls = 0
    var succeeds = true

    func reenableTap() -> Bool {
        calls += 1
        return succeeds
    }
}

final class FakeFrontmostProbe: FrontmostApplicationProbing {
    var bundle: String?
    var window: String?

    func frontmostBundleIdentifier() -> String? { bundle }
    func frontmostWindowIdentifier() -> String? { window }
}

final class TakeoverEventTapTests: XCTestCase {
    private func monitor(
        clock: TestClock,
        sink: RecordingTriggerSink,
        authorization: FakeTapRecoveryAuthorization = FakeTapRecoveryAuthorization(),
        reenabler: FakeTapReenabler = FakeTapReenabler()
    ) -> TakeoverTapHealthMonitor {
        TakeoverTapHealthMonitor(
            triggerSink: sink,
            authorization: authorization,
            reenabler: reenabler,
            healthLog: SafetyHealthLog(),
            clock: { clock.nowMS }
        )
    }

    // MARK: Classification and privacy

    func testPhysicalInputYieldsControlWhilePipEventsDoNot() {
        let classifier = TakeoverEventClassifier()
        let physical = TapInputEvent(
            timestampMS: 10,
            eventClass: .mouseMove,
            pipOrigin: nil
        )
        let observation = classifier.observation(for: physical)
        XCTAssertEqual(observation.eventClass, .mouseMove)
        XCTAssertEqual(observation.origin, .physicalUser)
        XCTAssertEqual(classifier.trigger(for: observation)?.reason, .physicalMouse)

        let generated = TapInputEvent(
            timestampMS: 11,
            eventClass: .keyDown,
            pipOrigin: .actuator
        )
        let generatedObservation = classifier.observation(for: generated)
        XCTAssertEqual(generatedObservation.origin, .pipGenerated)
        XCTAssertNil(classifier.trigger(for: generatedObservation))

        let ui = TapInputEvent(
            timestampMS: 12,
            eventClass: .mouseButton,
            pipOrigin: .ui
        )
        XCTAssertEqual(classifier.observation(for: ui).origin, .pipUI)
        XCTAssertNil(classifier.trigger(for: classifier.observation(for: ui)))
    }

    func testEmergencyChordIsACoarseClassWithNoKeyIdentity() {
        let classifier = TakeoverEventClassifier()
        let observation = classifier.observation(
            for: TapInputEvent(
                timestampMS: 20,
                eventClass: .keyDown,
                pipOrigin: nil,
                isEmergencyChord: true
            )
        )
        XCTAssertEqual(observation.eventClass, .emergencyChord)
        XCTAssertEqual(classifier.trigger(for: observation)?.reason, .emergencyChord)

        let mirror = Mirror(
            reflecting: TakeoverObservation(
                timestampMS: 20,
                eventClass: .keyDown,
                origin: .physicalUser
            )
        )
        XCTAssertEqual(
            Set(mirror.children.compactMap(\.label)),
            ["timestampMS", "eventClass", "origin"],
            "TakeoverObservation must not gain a field that could retain key identity"
        )
    }

    func testPipEventStampDistinguishesGeneratedAndUiEventsFromPhysicalInput() {
        let actuator = HIDEventStamp(origin: .actuator, nonce: 123)
        let ui = HIDEventStamp(origin: .ui, nonce: 456)
        XCTAssertEqual(HIDEventStamp.decode(actuator.userData), .actuator)
        XCTAssertEqual(HIDEventStamp.decode(ui.userData), .ui)
        XCTAssertTrue(HIDEventStamp.isPipGenerated(actuator.userData))
        XCTAssertNil(HIDEventStamp.decode(0))
        XCTAssertNil(HIDEventStamp.decode(0x1234_5678))
        XCTAssertNotEqual(actuator.userData, ui.userData)
    }

    // MARK: Disabled tap

    func testTapDisabledByTimeoutInhibitsAndAttemptsAuthorizedRecovery() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let authorization = FakeTapRecoveryAuthorization()
        let reenabler = FakeTapReenabler()
        let monitor = monitor(
            clock: clock,
            sink: sink,
            authorization: authorization,
            reenabler: reenabler
        )

        monitor.noteDisabled(.disabledByTimeout, atMS: 1_000)
        XCTAssertEqual(sink.triggers.first?.reason, .tapDisabledByTimeout)
        XCTAssertEqual(reenabler.calls, 1)
        XCTAssertEqual(monitor.status, .unknown, "a re-enable must be proven by a fresh heartbeat")
        XCTAssertFalse(
            monitor.tapHealth(nowMS: 1_100).isAutomationAllowed(nowMS: 1_100, maxAgeMS: 1_500)
        )

        monitor.noteTapAlive(atMS: 1_100)
        XCTAssertEqual(monitor.status, .healthy)
        XCTAssertTrue(
            monitor.tapHealth(nowMS: 1_100).isAutomationAllowed(nowMS: 1_100, maxAgeMS: 1_500)
        )
    }

    func testTapDisabledByUserInputIsAlsoHandled() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let reenabler = FakeTapReenabler()
        let monitor = monitor(clock: clock, sink: sink, reenabler: reenabler)
        monitor.noteDisabled(.disabledByUserInput, atMS: 1_000)
        XCTAssertEqual(sink.triggers.first?.reason, .tapDisabledByUserInput)
        XCTAssertEqual(reenabler.calls, 1)
    }

    func testIntentionalPermissionRevocationIsNeverOverridden() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let authorization = FakeTapRecoveryAuthorization()
        authorization.listenAccess = false
        let reenabler = FakeTapReenabler()
        let monitor = monitor(
            clock: clock,
            sink: sink,
            authorization: authorization,
            reenabler: reenabler
        )

        monitor.noteDisabled(.disabledByTimeout, atMS: 1_000)
        XCTAssertEqual(monitor.status, .permissionRevoked)
        XCTAssertEqual(reenabler.calls, 0)
        XCTAssertTrue(sink.triggers.contains { $0.reason == .permissionRevoked })

        // Even if access is later restored for another run, this monitor does not
        // auto-re-enable a revocation it did not cause.
        authorization.listenAccess = true
        monitor.attemptRecovery(atMS: 2_000)
        XCTAssertEqual(reenabler.calls, 0)
    }

    func testRecoveryRequiresAValidScopeAndIsThrottled() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let authorization = FakeTapRecoveryAuthorization()
        authorization.canReenable = false
        let reenabler = FakeTapReenabler()
        let monitor = monitor(
            clock: clock,
            sink: sink,
            authorization: authorization,
            reenabler: reenabler
        )
        monitor.noteDisabled(.disabledByTimeout, atMS: 1_000)
        XCTAssertEqual(reenabler.calls, 0)

        authorization.canReenable = true
        monitor.noteTapAlive(atMS: 1_100)
        monitor.noteDisabled(.disabledByTimeout, atMS: 1_100)
        XCTAssertEqual(reenabler.calls, 1)
        monitor.noteDisabled(.disabledByTimeout, atMS: 1_200)
        XCTAssertEqual(reenabler.calls, 1, "recovery attempts are rate-limited")
    }

    func testMissingOrStaleTapHealthNeverPermitsAutomation() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let monitor = monitor(clock: clock, sink: sink)
        XCTAssertFalse(
            monitor.tapHealth(nowMS: 1_000).isAutomationAllowed(nowMS: 1_000, maxAgeMS: 1_500)
        )
        monitor.noteTapAlive(atMS: 1_000)
        XCTAssertTrue(
            monitor.tapHealth(nowMS: 1_000).isAutomationAllowed(nowMS: 1_000, maxAgeMS: 1_500)
        )
        XCTAssertFalse(
            monitor.tapHealth(nowMS: 3_000).isAutomationAllowed(nowMS: 3_000, maxAgeMS: 1_500)
        )
    }

    func testPeriodicAuthorizationProbeReportsRevocationOnlyOnce() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let authorization = FakeTapRecoveryAuthorization()
        authorization.listenAccess = false
        let monitor = monitor(clock: clock, sink: sink, authorization: authorization)
        XCTAssertFalse(monitor.refreshAuthorization(atMS: 1_000))
        XCTAssertEqual(monitor.status, .permissionRevoked)
        XCTAssertEqual(sink.triggers.filter { $0.reason == .permissionRevoked }.count, 1)
        XCTAssertFalse(monitor.refreshAuthorization(atMS: 1_250))
        XCTAssertEqual(sink.triggers.filter { $0.reason == .permissionRevoked }.count, 1)
    }

    func testWatchdogDetectsAWedgeTapDuringAnActiveRun() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let monitor = monitor(clock: clock, sink: sink)
        monitor.noteTapAlive(atMS: 1_000)

        let watchdog = TakeoverTapWatchdog(
            monitor: monitor,
            isAttentionActive: { true },
            clock: { clock.nowMS }
        )
        XCTAssertTrue(watchdog.tick(nowMS: 3_000))
        XCTAssertEqual(sink.triggers.last?.reason, .tapWatchdogLoss)
        XCTAssertEqual(monitor.status, .unavailable)
    }

    // MARK: Focus / lock

    func testScopedFocusTransitionIsExpectedButAnUnrelatedStealIsNot() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let probe = FakeFrontmostProbe()
        let tap = TakeoverEventTap(
            triggerSink: sink,
            authorization: FakeTapRecoveryAuthorization(),
            tracker: nil,
            frontmostProbe: probe,
            clock: { clock.nowMS }
        )
        tap.setAttentionActive(true, expectedBundleIdentifier: "com.example.scoped")

        XCTAssertFalse(
            tap.noteFocusChange(
                frontmostBundleIdentifier: "com.example.scoped",
                windowIdentifier: nil,
                atMS: 1_000
            )
        )
        XCTAssertTrue(
            tap.noteFocusChange(
                frontmostBundleIdentifier: "com.example.other",
                windowIdentifier: nil,
                atMS: 1_000
            )
        )
        XCTAssertTrue(sink.triggers.contains { $0.reason == .unexpectedFocusSteal })

        tap.expectFrontmost(
            bundleIdentifier: "com.example.dialog",
            windowIdentifier: nil,
            untilMS: 1_500
        )
        XCTAssertFalse(
            tap.noteFocusChange(
                frontmostBundleIdentifier: "com.example.dialog",
                windowIdentifier: nil,
                atMS: 1_200
            )
        )
        XCTAssertTrue(
            tap.noteFocusChange(
                frontmostBundleIdentifier: "com.example.dialog",
                windowIdentifier: nil,
                atMS: 2_000
            )
        )
    }

    func testScreenLockIsReportedAsASafetyTrigger() {
        let clock = TestClock(1_000)
        let sink = RecordingTriggerSink()
        let monitor = monitor(clock: clock, sink: sink)
        monitor.reportScreenLocked(atMS: 1_000)
        XCTAssertEqual(sink.triggers.last?.reason, .screenLocked)
    }
}
