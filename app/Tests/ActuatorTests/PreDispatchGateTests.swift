// Final native pre-dispatch gate: mode, latch, tap health, permissions, native hash
// rechecks, approval binding, stability and single-use dispatch identity.

import XCTest
import PipSchema
@testable import PipShell

final class PreDispatchGateTests: XCTestCase {
    private func clickIntent(_ harness: ActuatorHarness, dispatchId: String = "dsp_gate_click") throws -> DispatchIntent {
        try harness.makeIntent(
            actionType: .click,
            target: ActuatorHarness.desktopPointTarget(),
            dispatchId: dispatchId
        )
    }

    func testAValidApprovedClickPassesTheFinalGate() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness)
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(ack.preDispatchCheck, "passed")
        XCTAssertEqual(harness.sink.classes.first, "move")
    }

    func testNoApprovalGrantIsAllowedWhenPolicyDidNotAsk() throws {
        let harness = ActuatorHarness()
        let intent = try harness.makeIntent(
            actionType: .click,
            target: ActuatorHarness.desktopPointTarget(),
            dispatchId: "dsp_no_grant",
            withApproval: false
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .posted)
    }

    func testPredictModeCannotUseAnExistingStepHandle() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_predict")
        let handle = try XCTUnwrap(harness.issueHandle(mode: .step))
        harness.modeGuard.setMode(.predict)
        let ack = try harness.actuator.dispatch(intent, handle: handle, runtime: harness.runtime)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("actuator handle"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testInhibitedLatchBlocksDispatchBeforeAnyEvent() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_inhibited")
        harness.safety.inhibit(reason: .userStop, detectedAtMS: harness.clock.nowMS)
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testMissingTapHealthAlwaysInhibitsAutomation() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_tap_missing")
        harness.tapHealth.health = TapHealth(
            status: .unknown,
            lastHeartbeatMS: nil,
            lastChangeMS: harness.clock.nowMS,
            reenableAttempts: 0,
            lastReenableMS: nil
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("takeover tap"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testMissingAccessibilityPermissionBlocksDispatch() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_permission")
        harness.permissions.snapshot = ActuatorPermissionSnapshot(
            capturedAtMS: harness.clock.nowMS,
            screenRecording: .granted,
            accessibility: .denied,
            inputMonitoringListen: .granted,
            inputMonitoringPost: .denied
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("Accessibility"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    // MARK: Post-grant mutation

    func testPostGrantTargetMutationIsRejectedByTheNativeHashRecheck() throws {
        let harness = ActuatorHarness()
        let original = try clickIntent(harness, dispatchId: "dsp_target_mutation")
        let mutated = try harness.mutatingProposal(original) { proposal in
            guard let targetValue = proposal["target"],
                  case .object(var target) = targetValue,
                  let coordinatesValue = target["coordinates"],
                  case .object(var coordinates) = coordinatesValue,
                  let pointValue = coordinates["point"],
                  case .object(var point) = pointValue else {
                return
            }
            point["x"] = .double(421)
            coordinates["point"] = .object(point)
            target["coordinates"] = .object(coordinates)
            proposal["target"] = .object(target)
        }
        let ack = try harness.dispatch(mutated)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("exact proposal"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testPostGrantPayloadMutationIsRejectedByTheNativeHashRecheck() throws {
        let harness = ActuatorHarness()
        let original = try harness.makeIntent(
            actionType: .typeText,
            payload: ActuatorHarness.textPayload("invented approved text"),
            dispatchId: "dsp_payload_mutation"
        )
        let mutated = try harness.mutatingProposal(original) { proposal in
            guard let payloadValue = proposal["payload"],
                  case .object(var payload) = payloadValue else { return }
            payload["text"] = .string("invented mutated text")
            proposal["payload"] = .object(payload)
        }
        let ack = try harness.dispatch(mutated)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
        XCTAssertFalse(harness.sink.classes.contains("unicode_text"))
    }

    func testPostGrantDisplayedFingerprintMutationIsRejected() throws {
        let harness = ActuatorHarness()
        let original = try clickIntent(harness, dispatchId: "dsp_fingerprint")
        let mutated = try harness.mutatingGrant(original) { grant in
            grant["displayed_content_fingerprint"] = .string(String(repeating: "b", count: 64))
        }
        let ack = try harness.dispatch(mutated)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("fingerprint"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testExpiredGrantIsRejected() throws {
        let harness = ActuatorHarness()
        let original = try clickIntent(harness, dispatchId: "dsp_expired")
        let mutated = try harness.mutatingGrant(original) { grant in
            grant["expires_at_ms"] = .int(1_050)
        }
        harness.clock.set(1_200)
        harness.refreshLiveHealth()
        let ack = try harness.dispatch(mutated)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testDuplicateDispatchIdIsRejectedAndNeverReplayed() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_duplicate")
        let first = try harness.dispatch(intent)
        XCTAssertEqual(first.status, .posted)
        let second = try harness.dispatch(intent)
        XCTAssertEqual(second.status, .rejected)
        XCTAssertTrue((second.detail.resolved ?? "").contains("never replayed"))
    }

    // MARK: Stability

    func testStaleTargetPatchAbortsAndRequestsAFreshObservation() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_stale")
        harness.stability.result = StabilityCheckResult(
            snapshot: harness.stability.result.snapshot,
            verdict: .stale(.targetPatchShifted)
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("re-observe"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testUnavailableStabilityProviderFailsClosed() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_unavailable")
        harness.stability.result = StabilityCheckResult(
            snapshot: harness.stability.result.snapshot,
            verdict: .unavailable("M3·1 provider not bound")
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testOldObservationAbortsBeforeTheProviderIsEvenConsulted() throws {
        let harness = ActuatorHarness()
        let original = try clickIntent(harness, dispatchId: "dsp_old")
        let mutated = try harness.mutatingIntent(original) { wire in
            wire["observation_age_ms"] = .int(10_000)
        }
        let ack = try harness.dispatch(mutated)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("observation age"))
    }

    func testGeometryEpochMismatchIsRejected() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_geometry")
        harness.stability.result = StabilityCheckResult(
            snapshot: StabilitySnapshot(
                capturedAtMS: harness.clock.nowMS - 10,
                frontmostBundleIdentifier: ActuatorHarness.bundleId,
                frontmostWindowId: ActuatorHarness.windowId,
                activeDisplayId: ActuatorHarness.displayId,
                geometryEpoch: 99,
                scopedWindowVisible: true,
                scopedWindowIsFrontmost: true,
                localPatchShiftPoints: 0
            ),
            verdict: .stable
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testFrontmostWindowMismatchIsRejected() throws {
        let harness = ActuatorHarness()
        let intent = try clickIntent(harness, dispatchId: "dsp_focus")
        harness.stability.result = StabilityCheckResult(
            snapshot: StabilitySnapshot(
                capturedAtMS: harness.clock.nowMS - 10,
                frontmostBundleIdentifier: "com.example.other",
                frontmostWindowId: "win_other",
                activeDisplayId: ActuatorHarness.displayId,
                geometryEpoch: ActuatorHarness.geometryEpoch,
                scopedWindowVisible: true,
                scopedWindowIsFrontmost: false,
                localPatchShiftPoints: 0
            ),
            verdict: .stable
        )
        let ack = try harness.dispatch(intent)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }

    func testUnknownFocusStateCannotDispatch() throws {
        let harness = ActuatorHarness()
        let original = try harness.makeIntent(
            actionType: .typeText,
            payload: ActuatorHarness.textPayload("invented text"),
            dispatchId: "dsp_unknown_focus"
        )
        let mutated = try harness.mutatingIntent(original) { wire in
            wire["focus_state"] = .string(FocusState.unknown.rawValue)
        }
        let ack = try harness.dispatch(mutated)
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
    }
}
