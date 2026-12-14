// M3·2 merged capture+dispatch integration scaffolding (synthetic).
//
// These tests compose the production safety latch, pre-dispatch gate, actuator,
// tracker and telemetry with an in-memory event sink and a synthetic frame queue.
// They demonstrate contract behaviour under frame flooding, stalled inference,
// reconnect, duplicate intent and mid-drag Stop. They are NOT native macOS hardware
// evidence; the measured cutoff gate must still be verified on disposable macOS apps.

import XCTest
import PipSchema
@testable import PipShell

final class BoundedFrameQueue {
    private let lock = NSLock()
    private let capacity: Int
    private var frames: [Int] = []
    private var _dropped = 0
    private var next = 0

    init(capacity: Int) { self.capacity = max(1, capacity) }

    func push() {
        lock.lock()
        defer { lock.unlock() }
        if frames.count >= capacity {
            _dropped += 1
            return
        }
        frames.append(next)
        next += 1
    }

    var dropped: Int {
        lock.lock()
        defer { lock.unlock() }
        return _dropped
    }

    var count: Int {
        lock.lock()
        defer { lock.unlock() }
        return frames.count
    }
}

final class M3NativeIntegrationTests: XCTestCase {
    func testFrameFloodStaysBoundedAndStopStillInhibitsNewEvents() throws {
        let harness = NativeIntegrationHarness()
        harness.clock.advance(20)
        harness.refresh()
        let queue = BoundedFrameQueue(capacity: 16)
        let flood = expectation(description: "frame flood finished")
        DispatchQueue.global(qos: .userInitiated).async {
            for _ in 0..<5_000 { queue.push() }
            flood.fulfill()
        }
        wait(for: [flood], timeout: 2.0)
        XCTAssertLessThanOrEqual(queue.count, 16)
        XCTAssertGreaterThan(queue.dropped, 0)

        let before = try harness.dispatch(
            harness.makeIntent(
                actionType: .click,
                target: NativeIntegrationHarness.pointTarget(),
                dispatchId: "dsp_flood_before"
            )
        )
        XCTAssertEqual(before.status, .posted)
        let beforeCount = harness.sink.postedEventCount

        harness.safety.inhibit(reason: .physicalMouse, detectedAtMS: harness.clock.nowMS)
        let after = try harness.dispatch(
            harness.makeIntent(
                actionType: .click,
                target: NativeIntegrationHarness.pointTarget(),
                dispatchId: "dsp_flood_after"
            )
        )
        XCTAssertEqual(after.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, beforeCount)
    }

    func testStalledInferenceDoesNotDelayStopOrCleanup() throws {
        let harness = NativeIntegrationHarness()
        let stall = DispatchSemaphore(value: 0)
        let stalled = DispatchSemaphore(value: 0)
        DispatchQueue.global(qos: .utility).async {
            stalled.signal()
            stall.wait()
        }
        XCTAssertEqual(stalled.wait(timeout: .now() + 1.0), .success)

        harness.tracker.noteModifierPressed(.command)
        let done = expectation(description: "stop returned")
        DispatchQueue.global().async {
            harness.safety.inhibit(reason: .userStop, detectedAtMS: harness.clock.nowMS)
            done.fulfill()
        }
        wait(for: [done], timeout: 1.0)
        XCTAssertEqual(harness.poster.modifiers, [.command])
        XCTAssertFalse(harness.tracker.hasHeldPipInput)
        stall.signal()
    }

    func testReconnectRequiresNewGenerationAndRejectsStaleOrDuplicateIntents() throws {
        let harness = NativeIntegrationHarness(sessionId: "ses_integration_a")
        let oldIntent = try harness.makeIntent(
            actionType: .click,
            target: NativeIntegrationHarness.pointTarget(),
            dispatchId: "dsp_reconnect"
        )
        let first = try harness.dispatch(oldIntent)
        XCTAssertEqual(first.status, .posted)

        harness.safety.inhibit(reason: .userStop, detectedAtMS: harness.clock.nowMS)
        harness.sessionId = "ses_integration_b"
        harness.arm()

        // The old-generation intent is refused after reconnect.
        let stale = try harness.dispatch(oldIntent)
        XCTAssertEqual(stale.status, .rejected)
        XCTAssertEqual(harness.registry.consumedCount, 1)

        // Even under the new session, the same dispatch id is never replayed.
        let duplicate = try harness.makeIntent(
            actionType: .click,
            target: NativeIntegrationHarness.pointTarget(),
            dispatchId: "dsp_reconnect"
        )
        let duplicateAck = try harness.dispatch(duplicate)
        XCTAssertEqual(duplicateAck.status, .rejected)
        XCTAssertTrue((duplicateAck.detail.resolved ?? "").contains("never replayed"))

        let fresh = try harness.makeIntent(
            actionType: .click,
            target: NativeIntegrationHarness.pointTarget(),
            dispatchId: "dsp_reconnect_fresh"
        )
        let freshAck = try harness.dispatch(fresh)
        XCTAssertEqual(freshAck.status, .posted)
    }

    func testStopMidDragLeavesNoHeldButtonAndNoNewEvents() throws {
        let harness = NativeIntegrationHarness()
        harness.dragResolver.plan = DragPlan(
            start: DesktopLocation(x: 200, y: 180),
            end: DesktopLocation(x: 500, y: 380)
        )
        harness.sink.onEvent = { count in
            if count == 3 {
                harness.safety.inhibit(reason: .physicalMouse, detectedAtMS: harness.clock.nowMS)
            }
        }
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .drag,
                target: NativeIntegrationHarness.pointTarget(),
                dispatchId: "dsp_integration_drag"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(harness.sink.postedEventCount, 3)
        XCTAssertEqual(harness.poster.buttons, [.left])
        XCTAssertFalse(harness.tracker.hasHeldPipInput)
    }

    func testCutoffLatencyReportSeparatesIntervalsWithRawCounts() {
        let harness = NativeIntegrationHarness()
        let samples = 5
        for index in 0..<samples {
            if index > 0 {
                harness.arm()
            }
            harness.clock.advance(3)
            harness.tracker.noteModifierPressed(.shift)
            harness.safety.inhibit(
                reason: .userStop,
                detectedAtMS: harness.clock.nowMS - 2
            )
        }
        let report = harness.safety.telemetry.report(hardware: "synthetic integration host")
        XCTAssertEqual(report.inhibit.sampleCount, samples)
        XCTAssertEqual(report.cleanup.sampleCount, samples)
        XCTAssertNotNil(report.inhibit.p50MS)
        XCTAssertNotNil(report.inhibit.p95MS)
        XCTAssertNotNil(report.inhibit.maxMS)
        XCTAssertNotNil(report.cleanup.p50MS)
        XCTAssertNotNil(report.cleanup.p95MS)
        XCTAssertNotNil(report.cleanup.maxMS)
        XCTAssertEqual(report.targetMS, 100)
        XCTAssertFalse(report.inhibit.targetVerifiedOnHardware)
        XCTAssertFalse(report.cleanup.targetVerifiedOnHardware)
        XCTAssertEqual(report.hardware, "synthetic integration host")
    }

    func testTapHealthLossAndPermissionRevocationBlockTheNextDispatch() throws {
        let harness = NativeIntegrationHarness()
        let firstIntent = try harness.makeIntent(
            actionType: .move,
            target: NativeIntegrationHarness.pointTarget(),
            dispatchId: "dsp_integration_health"
        )
        harness.tapHealth.health = TapHealth(
            status: .disabledByTimeout,
            lastHeartbeatMS: harness.clock.nowMS - 10,
            lastChangeMS: harness.clock.nowMS,
            reenableAttempts: 1,
            lastReenableMS: nil
        )
        let unhealthy = try harness.dispatch(firstIntent)
        XCTAssertEqual(unhealthy.status, .rejected)

        harness.refresh()
        let secondIntent = try harness.makeIntent(
            actionType: .move,
            target: NativeIntegrationHarness.pointTarget(),
            dispatchId: "dsp_integration_permission"
        )
        harness.permissions.accessibility = .denied
        let revoked = try harness.dispatch(secondIntent)
        XCTAssertEqual(revoked.status, .rejected)
    }
}
