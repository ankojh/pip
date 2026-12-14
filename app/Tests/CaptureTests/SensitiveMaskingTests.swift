import CoreGraphics
import XCTest
@testable import PipShell

final class SensitiveMaskingTests: XCTestCase {
    func testUserExcludedRegionsAreMaskedBeforePixelsLeaveCapture() throws {
        let request = makeRequest(
            accessibility: .denied,
            secureInput: false,
            userRegions: [CGRect(x: 5, y: 5, width: 5, height: 5)]
        )
        let plan = try CaptureTestSupport.maskPlan(
            from: SensitiveMaskPolicy.decide(request)
        )
        XCTAssertEqual(plan.maskVersion, "mask-v1")
        XCTAssertTrue(plan.degradedSecureFieldDetection)
        XCTAssertEqual(plan.regions.count, 1)
        XCTAssertEqual(plan.regions.first?.source, .userExcludedRegion)
        XCTAssertEqual(
            plan.regions.first?.rectNativePx,
            CGRect(x: 10, y: 10, width: 10, height: 10)
        )
        XCTAssertEqual(plan.maskPlanHash.count, 64)

        let image = try CaptureTestSupport.image(
            width: 40,
            height: 30,
            pixel: PipRGBAPixel(red: 10, green: 20, blue: 30)
        )
        let masked = try SensitiveRegionMasker.apply(plan: plan, to: image)
        XCTAssertEqual(masked.maskVersion, "mask-v1")
        XCTAssertEqual(masked.maskedPixelCount, 100)
        XCTAssertEqual(
            masked.raster.pixel(x: 15, y: 15),
            PipRGBAPixel(red: 0, green: 0, blue: 0, alpha: 255)
        )
        XCTAssertEqual(
            masked.raster.pixel(x: 5, y: 5),
            PipRGBAPixel(red: 10, green: 20, blue: 30, alpha: 255)
        )
    }

    func testAXDisabledSecureInputPausesWithoutRequestingAccessibility() throws {
        let decision = SensitiveMaskPolicy.decide(
            makeRequest(accessibility: .denied, secureInput: true)
        )
        let pause = try CaptureTestSupport.pause(from: decision)
        XCTAssertEqual(pause.code, .secureInputWithoutLocatableField)
        XCTAssertTrue(pause.message.contains("Accessibility"))
        XCTAssertTrue(pause.message.contains("does not request"))
        XCTAssertTrue(pause.guidance.contains("never asks"))
    }

    func testAXAuthorizedSecureTextFieldIsMasked() throws {
        let request = makeRequest(
            accessibility: .authorized,
            secureInput: true,
            fields: [
                SensitiveFieldObservation(
                    role: SensitiveRegionPolicy.secureTextFieldRole,
                    rectGlobalPt: CGRect(x: 5, y: 5, width: 5, height: 5)
                )
            ]
        )
        let plan = try CaptureTestSupport.maskPlan(
            from: SensitiveMaskPolicy.decide(request)
        )
        XCTAssertFalse(plan.degradedSecureFieldDetection)
        XCTAssertEqual(plan.regions.count, 1)
        XCTAssertEqual(plan.regions.first?.source, .secureTextField)
        XCTAssertEqual(
            plan.regions.first?.rectNativePx,
            CGRect(x: 10, y: 10, width: 10, height: 10)
        )
        XCTAssertTrue(plan.explanation.contains("AXSecureTextField"))
    }

    func testAXAuthorizedSecureInputWithoutLocatableFieldPauses() throws {
        let decision = SensitiveMaskPolicy.decide(
            makeRequest(accessibility: .authorized, secureInput: true)
        )
        let pause = try CaptureTestSupport.pause(from: decision)
        XCTAssertEqual(pause.code, .secureInputWithoutLocatableField)
        XCTAssertTrue(pause.message.contains("no AXSecureTextField"))
    }

    func testAXDisabledWithoutSecureInputMarksDegradedDetection() throws {
        let plan = try CaptureTestSupport.maskPlan(
            from: SensitiveMaskPolicy.decide(
                makeRequest(accessibility: .denied, secureInput: false)
            )
        )
        XCTAssertTrue(plan.degradedSecureFieldDetection)
        XCTAssertFalse(plan.secureInputActive)
        XCTAssertTrue(plan.explanation.contains("degraded"))
        XCTAssertTrue(plan.explanation.contains("never requests Accessibility"))
    }

    func testFractionalMaskRegionsAreRoundedOutwardToWholePixels() throws {
        let request = SensitiveMaskRequest(
            captureOriginGlobalPt: .zero,
            backingScale: 1,
            captureSizePx: CGSize(width: 10, height: 10),
            accessibility: .denied,
            secureEventInputActive: false,
            userExcludedGlobalPt: [CGRect(x: 1.2, y: 1.2, width: 2.1, height: 2.1)]
        )
        let plan = try CaptureTestSupport.maskPlan(
            from: SensitiveMaskPolicy.decide(request)
        )
        XCTAssertEqual(
            plan.regions.first?.rectNativePx,
            CGRect(x: 1, y: 1, width: 3, height: 3)
        )
        let image = try CaptureTestSupport.image(width: 10, height: 10)
        let masked = try SensitiveRegionMasker.apply(plan: plan, to: image)
        XCTAssertEqual(masked.maskedPixelCount, 9)
        for y in 1..<4 {
            for x in 1..<4 {
                XCTAssertEqual(masked.raster.pixel(x: x, y: y)?.red, UInt8(0))
                XCTAssertEqual(masked.raster.pixel(x: x, y: y)?.alpha, UInt8(255))
            }
        }
        XCTAssertEqual(masked.raster.pixel(x: 0, y: 0)?.red, UInt8(40))
    }

    func testMaskedPixelsAreOpaqueBlackAndMetadataNamesEveryRegion() throws {
        let request = makeRequest(
            accessibility: .authorized,
            secureInput: true,
            fields: [
                SensitiveFieldObservation(
                    role: SensitiveRegionPolicy.secureTextFieldRole,
                    rectGlobalPt: CGRect(x: 1, y: 1, width: 2, height: 2)
                )
            ],
            userRegions: [CGRect(x: 10, y: 10, width: 5, height: 5)]
        )
        let plan = try CaptureTestSupport.maskPlan(
            from: SensitiveMaskPolicy.decide(request)
        )
        XCTAssertEqual(plan.regions.count, 2)
        XCTAssertEqual(
            Set(plan.regions.map(\.source)),
            [.secureTextField, .userExcludedRegion]
        )
        let masked = try SensitiveRegionMasker.apply(
            plan: plan,
            to: CaptureTestSupport.image(width: 40, height: 30)
        )
        XCTAssertEqual(masked.maskedRegions.count, 2)
        XCTAssertEqual(masked.maskedPixelCount, 16 + 100)
        XCTAssertEqual(
            masked.raster.pixel(x: 3, y: 3),
            PipRGBAPixel(red: 0, green: 0, blue: 0, alpha: 255)
        )
        XCTAssertEqual(
            masked.raster.pixel(x: 20, y: 20),
            PipRGBAPixel(red: 0, green: 0, blue: 0, alpha: 255)
        )
    }

    func testSecureTextFieldRoleIsAXSecureTextField() {
        XCTAssertEqual(SensitiveRegionPolicy.secureTextFieldRole, "AXSecureTextField")
        XCTAssertTrue(
            SensitiveFieldObservation(
                role: "AXSecureTextField",
                rectGlobalPt: .zero
            ).isSecureTextField
        )
        XCTAssertFalse(
            SensitiveFieldObservation(
                role: "AXTextField",
                rectGlobalPt: .zero
            ).isSecureTextField
        )
    }

    func testInvalidCaptureGeometryPausesInsteadOfReturningPixels() throws {
        let decision = SensitiveMaskPolicy.decide(
            SensitiveMaskRequest(
                captureOriginGlobalPt: .zero,
                backingScale: 0,
                captureSizePx: .zero,
                accessibility: .denied,
                secureEventInputActive: false
            )
        )
        let pause = try CaptureTestSupport.pause(from: decision)
        XCTAssertEqual(pause.code, .invalidCaptureGeometry)
    }

    // MARK: Helper

    private func makeRequest(
        accessibility: AccessibilityAvailability,
        secureInput: Bool,
        fields: [SensitiveFieldObservation] = [],
        userRegions: [CGRect] = []
    ) -> SensitiveMaskRequest {
        SensitiveMaskRequest(
            captureOriginGlobalPt: .zero,
            backingScale: 2,
            captureSizePx: CGSize(width: 40, height: 30),
            accessibility: accessibility,
            secureEventInputActive: secureInput,
            secureFields: fields,
            userExcludedGlobalPt: userRegions
        )
    }
}
