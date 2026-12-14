// Explicit permission separation and honest capability advertisement.

import XCTest
import PipSchema
@testable import PipShell

final class FakeAccessibilityController: AccessibilityPermissionProviding {
    var status: PermissionStatus = .granted
    var prompts = 0

    func accessibilityStatus() -> PermissionStatus { status }

    func requestAccessibilityIfUserInitiated() -> PermissionStatus {
        prompts += 1
        return status
    }
}

final class FakeInputMonitoringController: InputMonitoringPermissionProviding {
    var listen: PermissionStatus = .granted
    var post: PermissionStatus = .granted
    var prompts = 0

    func listenStatus() -> PermissionStatus { listen }
    func postStatus() -> PermissionStatus { post }

    func requestListenAccessIfUserInitiated() -> PermissionStatus {
        prompts += 1
        return listen
    }
}

final class FakeScreenRecordingController: ScreenRecordingStatusProviding {
    var status: PermissionStatus = .granted
    func screenRecordingStatus() -> PermissionStatus { status }
}

final class PermissionRegistryTests: XCTestCase {
    private func makeRegistry(
        accessibility: FakeAccessibilityController = FakeAccessibilityController(),
        input: FakeInputMonitoringController = FakeInputMonitoringController(),
        screen: FakeScreenRecordingController = FakeScreenRecordingController(),
        clock: TestClock = TestClock(1_000)
    ) -> PermissionRegistry {
        PermissionRegistry(
            accessibility: accessibility,
            inputMonitoring: input,
            screenRecording: screen,
            clock: { clock.nowMS }
        )
    }

    private func healthyTap(atMS: Int = 1_000) -> TapHealth {
        TapHealth(
            status: .healthy,
            lastHeartbeatMS: atMS,
            lastChangeMS: atMS,
            reenableAttempts: 0,
            lastReenableMS: nil
        )
    }

    func testRefreshingNeverPromptsForAnyPermission() {
        let accessibility = FakeAccessibilityController()
        let input = FakeInputMonitoringController()
        let registry = makeRegistry(accessibility: accessibility, input: input)
        _ = registry.refresh()
        _ = registry.capabilities(nowMS: 1_000, tapHealth: healthyTap())
        XCTAssertEqual(accessibility.prompts, 0)
        XCTAssertEqual(input.prompts, 0)
    }

    func testAllCapabilitiesAreSupportedOnlyWhenPermissionsAndTapHealthHold() {
        let registry = makeRegistry()
        let advertisement = registry.capabilities(nowMS: 1_000, tapHealth: healthyTap())
        XCTAssertTrue(advertisement.canDispatchNativeInput)
        XCTAssertTrue(advertisement.supports(.pointer))
        XCTAssertTrue(advertisement.supports(.keyboard))
        XCTAssertTrue(advertisement.supports(.drag))
        XCTAssertTrue(advertisement.supports(.scroll))
        XCTAssertTrue(advertisement.supports(.unicodeText))
        XCTAssertTrue(advertisement.supports(.windowFocus))
        XCTAssertTrue(advertisement.supports(.takeoverTap))
        XCTAssertTrue(advertisement.supports(.emergencyChord))
        XCTAssertTrue(advertisement.offlineFallbackAvailable)
        XCTAssertTrue(advertisement.supports(ActuatorCapabilityName.action(.click)))
        XCTAssertFalse(advertisement.supports(ActuatorCapabilityName.action(.wait)))
    }

    func testMissingTapHealthBlocksAutomationEvenWithAllPermissions() {
        let registry = makeRegistry()
        let advertisement = registry.capabilities(
            nowMS: 1_000,
            tapHealth: TapHealth(
                status: .unknown,
                lastHeartbeatMS: nil,
                lastChangeMS: 1_000,
                reenableAttempts: 0,
                lastReenableMS: nil
            )
        )
        XCTAssertFalse(advertisement.canDispatchNativeInput)
        XCTAssertFalse(advertisement.supports(.pointer))
        XCTAssertFalse(advertisement.supports(.keyboard))
        XCTAssertTrue(advertisement.blockedReasons.contains { $0.contains("takeover tap") })
    }

    func testInputMonitoringIsNotImpliedByScreenRecordingOrAccessibility() {
        let input = FakeInputMonitoringController()
        input.listen = .denied
        let registry = makeRegistry(input: input)
        let advertisement = registry.capabilities(nowMS: 1_000, tapHealth: healthyTap())
        XCTAssertTrue(advertisement.permissions.screenRecording.isGranted)
        XCTAssertTrue(advertisement.permissions.accessibility.isGranted)
        XCTAssertFalse(advertisement.permissions.inputMonitoringListen.isGranted)
        XCTAssertFalse(advertisement.canDispatchNativeInput)
        XCTAssertFalse(advertisement.supports(.takeoverTap))
    }

    func testRevocationTransitionIsCountedOnce() {
        let input = FakeInputMonitoringController()
        let clock = TestClock(1_000)
        var revocations = 0
        let registry = PermissionRegistry(
            accessibility: FakeAccessibilityController(),
            inputMonitoring: input,
            screenRecording: FakeScreenRecordingController(),
            clock: { clock.nowMS },
            onRevocation: { _ in revocations += 1 }
        )
        _ = registry.refresh()
        input.listen = .denied
        clock.advance(10)
        _ = registry.refresh()
        XCTAssertEqual(registry.revocationCount, 1)
        XCTAssertEqual(revocations, 1)
        XCTAssertEqual(registry.lastRevokedPermissions, [.inputMonitoring])

        clock.advance(10)
        _ = registry.refresh()
        XCTAssertEqual(registry.revocationCount, 1, "a continuing denial is not a new revocation")
    }

    func testUserInitiatedRequestTouchesExactlyOneGrant() {
        let accessibility = FakeAccessibilityController()
        let input = FakeInputMonitoringController()
        let registry = makeRegistry(accessibility: accessibility, input: input)
        _ = registry.requestUserInitiated(.accessibility)
        XCTAssertEqual(accessibility.prompts, 1)
        XCTAssertEqual(input.prompts, 0)
        _ = registry.requestUserInitiated(.inputMonitoring)
        XCTAssertEqual(input.prompts, 1)
    }

    func testLiveTapRecoveryRequiresCurrentAccessAndValidScope() {
        let input = FakeInputMonitoringController()
        let authorization = LiveTapRecoveryAuthorization(
            inputMonitoring: input,
            scopeIsValid: { true }
        )
        XCTAssertTrue(authorization.canReenableTap())
        input.listen = .denied
        XCTAssertFalse(authorization.listenAccessGranted())
        XCTAssertFalse(authorization.canReenableTap())

        let scopedOut = LiveTapRecoveryAuthorization(
            inputMonitoring: FakeInputMonitoringController(),
            scopeIsValid: { false }
        )
        XCTAssertFalse(scopedOut.canReenableTap())
    }
}
