import XCTest
import CoreGraphics
@testable import PipShell

final class CaptureExclusionRegistryTests: XCTestCase {
    func testRegistrationRecordsWindowIdsAndGeometryForM31CaptureFiltering() {
        let registry = PipCaptureExclusionRegistry(clock: { 1_234 })
        let bar = registry.register(
            windowNumber: 77,
            role: .l0Bar,
            frame: CGRect(x: 10, y: 20, width: 420, height: 48)
        )
        XCTAssertEqual(bar.windowNumber, 77)
        XCTAssertEqual(bar.role, .l0Bar)
        XCTAssertEqual(bar.registeredAtMonotonicMS, 1_234)
        XCTAssertEqual(bar.pixelProofOwner, "M3·1")
        XCTAssertTrue(registry.isRegistered(windowNumber: 77))
        XCTAssertEqual(registry.windowNumbers(), [77])
        XCTAssertEqual(registry.frames(for: .l0Bar).count, 1)
    }

    func testRegistrationNeverClaimsPixelExclusionProof() {
        XCTAssertEqual(PipCaptureExclusionRegistry.pixelProofOwner, "M3·1")
        XCTAssertTrue(
            PipCaptureExclusionRegistry.registrationNote.contains("registration")
        )
        XCTAssertTrue(
            PipCaptureExclusionRegistry.registrationNote.contains("M3·1")
        )
        let registry = PipCaptureExclusionRegistry(clock: { 0 })
        let registered = registry.register(
            windowNumber: 9,
            role: .l2Drawer,
            frame: .zero
        )
        XCTAssertEqual(registered.pixelProofOwner, "M3·1")
    }

    func testFrameUpdatesAndUnregistration() {
        let registry = PipCaptureExclusionRegistry(clock: { 10 })
        registry.register(windowNumber: 11, role: .l1Popover, frame: .zero)
        registry.updateFrame(
            windowNumber: 11,
            frame: CGRect(x: 1, y: 2, width: 3, height: 4)
        )
        XCTAssertEqual(registry.snapshot().first?.frame, CGRect(x: 1, y: 2, width: 3, height: 4))
        registry.unregister(windowNumber: 11)
        XCTAssertFalse(registry.isRegistered(windowNumber: 11))
        XCTAssertTrue(registry.snapshot().isEmpty)

        registry.register(windowNumber: 21, role: .stageNotice, frame: .zero)
        registry.register(windowNumber: 22, role: .l3Inspector, frame: .zero)
        registry.unregisterAll()
        XCTAssertTrue(registry.snapshot().isEmpty)
    }
}
