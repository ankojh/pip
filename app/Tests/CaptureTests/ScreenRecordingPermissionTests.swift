import XCTest
@testable import PipShell

final class ScreenRecordingPermissionTests: XCTestCase {
    func testPermissionIsRequestedOnlyWhenUserInitiatedAndNotDetermined() {
        let probe = CaptureTestPermissionProbe(preflight: false, request: false)
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertEqual(controller.status, .notDetermined)
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: false), .notDetermined)
        XCTAssertEqual(probe.requestCount, 0)
        XCTAssertFalse(controller.hasRequestedAuthorization)

        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .denied)
        XCTAssertEqual(probe.requestCount, 1)
        XCTAssertTrue(controller.hasRequestedAuthorization)
        XCTAssertFalse(controller.fallback.liveCaptureAvailable)
    }

    func testUserInitiatedRequestCanGrantAccess() {
        let probe = CaptureTestPermissionProbe(preflight: false, request: true)
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .authorized)
        XCTAssertEqual(probe.requestCount, 1)
        XCTAssertTrue(controller.fallback.liveCaptureAvailable)
        XCTAssertFalse(controller.recoveryGuidance.canPromptAgain)
    }

    func testDeniedPermissionIsNeverRequestedAgain() {
        let probe = CaptureTestPermissionProbe(preflight: false, request: false)
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .denied)
        XCTAssertEqual(probe.requestCount, 1)
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .denied)
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: false), .denied)
        XCTAssertEqual(probe.requestCount, 1)
        XCTAssertFalse(controller.recoveryGuidance.canPromptAgain)
        XCTAssertTrue(
            controller.recoveryGuidance.steps.contains {
                $0.contains("System Settings")
            }
        )
    }

    func testRevokingScreenRecordingMidRunHaltsAndGuidesRecovery() {
        let probe = CaptureTestPermissionProbe(preflight: true)
        var halts: [ScreenRecordingHalt] = []
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 1_234 },
            onCaptureHalted: { halts.append($0) }
        )
        XCTAssertEqual(controller.beginRun(), .authorized)
        probe.preflightResult = false

        XCTAssertEqual(controller.refresh(), .revokedMidRun)
        XCTAssertEqual(halts.count, 1)
        XCTAssertEqual(halts.first?.reason, .revokedMidRun)
        XCTAssertEqual(halts.first?.occurredAtMonotonicMs, 1_234)
        XCTAssertFalse(controller.scopeIndicator.isLive)

        XCTAssertEqual(controller.refresh(), .revokedMidRun)
        XCTAssertEqual(halts.count, 1)
        XCTAssertEqual(controller.status, .revokedMidRun)
        XCTAssertFalse(controller.recoveryGuidance.canPromptAgain)
        XCTAssertTrue(controller.recoveryGuidance.headline.contains("revoked"))
        XCTAssertTrue(
            controller.recoveryGuidance.steps.contains {
                $0.contains("System Settings")
            }
        )
        XCTAssertFalse(controller.fallback.liveCaptureAvailable)
        XCTAssertTrue(controller.fallback.syntheticWorldsAvailable)
        XCTAssertTrue(controller.fallback.offlineSideToolsAvailable)
    }

    func testNoteMidRunRevocationIsIdempotent() {
        let probe = CaptureTestPermissionProbe(preflight: true)
        var haltCount = 0
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 500 },
            onCaptureHalted: { _ in haltCount += 1 }
        )
        XCTAssertEqual(controller.beginRun(), .authorized)
        XCTAssertEqual(controller.noteMidRunRevocation(), .revokedMidRun)
        XCTAssertEqual(controller.noteMidRunRevocation(), .revokedMidRun)
        XCTAssertEqual(haltCount, 1)
    }

    func testDeniedPermissionKeepsSyntheticAndOfflineFallbacksAvailable() {
        let probe = CaptureTestPermissionProbe(preflight: false)
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertEqual(controller.status, .notDetermined)
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .denied)
        let fallback = controller.fallback
        XCTAssertFalse(fallback.liveCaptureAvailable)
        XCTAssertTrue(fallback.syntheticWorldsAvailable)
        XCTAssertTrue(fallback.offlineSideToolsAvailable)
        XCTAssertTrue(fallback.explanation.contains("Synthetic worlds"))
        XCTAssertTrue(fallback.explanation.contains("will not prompt"))
    }

    func testScopeIndicatorTracksLiveCaptureScope() {
        let probe = CaptureTestPermissionProbe(preflight: true)
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertFalse(controller.scopeIndicator.isLive)
        controller.recordCaptureScope(
            captureScope: .chosenDisplay,
            displayId: "2",
            windowId: nil
        )
        XCTAssertTrue(controller.scopeIndicator.isLive)
        XCTAssertEqual(controller.scopeIndicator.captureScope, .chosenDisplay)
        XCTAssertEqual(controller.scopeIndicator.displayId, "2")
        XCTAssertTrue(controller.scopeIndicator.summary.contains("display 2"))
        controller.clearCaptureScope()
        XCTAssertFalse(controller.scopeIndicator.isLive)
        XCTAssertEqual(controller.scopeIndicator.captureScope, .none)
    }

    func testRefreshAdoptsAGrantMadeInSystemSettingsWithoutPrompting() {
        let probe = CaptureTestPermissionProbe(preflight: false, request: false)
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .denied)
        XCTAssertEqual(probe.requestCount, 1)
        probe.preflightResult = true
        XCTAssertEqual(controller.refresh(), .authorized)
        XCTAssertEqual(probe.requestCount, 1)
        XCTAssertTrue(controller.isAuthorized)
    }

    func testUnavailablePlatformReportsUnavailableWithoutRequesting() {
        let probe = CaptureTestPermissionProbe(
            preflight: false,
            request: true,
            platform: false
        )
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 100 }
        )
        XCTAssertEqual(controller.status, .unavailable)
        XCTAssertEqual(controller.requestIfNeeded(userInitiated: true), .unavailable)
        XCTAssertEqual(probe.requestCount, 0)
        XCTAssertFalse(controller.fallback.liveCaptureAvailable)
        XCTAssertTrue(controller.fallback.syntheticWorldsAvailable)
        XCTAssertEqual(controller.recoveryGuidance.status, .unavailable)
    }
}
