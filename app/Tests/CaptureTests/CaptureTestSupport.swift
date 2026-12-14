// Shared, synthetic-only helpers for the M3·1 capture tests.
//
// Nothing here reads a real screen, grants a permission, or posts input. The fixture
// is committed JSON; images are generated in memory.

import CoreGraphics
import Foundation
import XCTest
import PipSchema
@testable import PipShell

enum CaptureTestError: Error {
    case unexpectedDecision
    case missingFixtureValue(String)
}

enum CaptureTestSupport {
    static func fixture() throws -> [String: Any] {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("Fixtures/geometry_epoch_fixtures.json")
        let data = try Data(contentsOf: url)
        return try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
    }

    static func number(_ value: Any?) -> Double {
        (value as? NSNumber)?.doubleValue ?? .nan
    }

    static func integer(_ value: Any?) -> Int {
        (value as? NSNumber)?.intValue ?? 0
    }

    static func display(from dictionary: [String: Any]) throws -> CaptureDisplayGeometry {
        try CaptureDisplayGeometry(
            displayId: dictionary["display_id"] as? String ?? "",
            nativeSizePx: CGSize(
                width: CGFloat(number(dictionary["native_width_px"])),
                height: CGFloat(number(dictionary["native_height_px"]))
            ),
            backingScale: CGFloat(number(dictionary["backing_scale"])),
            originGlobalPt: CGPoint(
                x: CGFloat(number(dictionary["origin_x"])),
                y: CGFloat(number(dictionary["origin_y"]))
            ),
            isPrimary: dictionary["is_primary"] as? Bool ?? false
        )
    }

    static func window(from dictionary: [String: Any]) throws -> CaptureWindowGeometry {
        try CaptureWindowGeometry(
            windowId: dictionary["window_id"] as? String ?? "",
            displayId: dictionary["display_id"] as? String ?? "",
            originGlobalPt: CGPoint(
                x: CGFloat(number(dictionary["origin_x"])),
                y: CGFloat(number(dictionary["origin_y"]))
            ),
            sizePt: CGSize(
                width: CGFloat(number(dictionary["width"])),
                height: CGFloat(number(dictionary["height"]))
            )
        )
    }

    static func transform(
        from caseDictionary: [String: Any],
        displays: [[String: Any]],
        epoch: GeometryEpoch = GeometryEpoch(3)
    ) throws -> RetinaCoordinateTransform {
        let displayId = caseDictionary["display_id"] as? String ?? ""
        guard let displayDictionary = displays.first(where: {
            $0["display_id"] as? String == displayId
        }) else {
            throw CaptureTestError.missingFixtureValue("display \(displayId)")
        }
        let display = try display(from: displayDictionary)
        let window: CaptureWindowGeometry?
        if let windowDictionary = caseDictionary["window"] as? [String: Any] {
            window = try self.window(from: windowDictionary)
        } else {
            window = nil
        }
        let cropDictionary = try XCTUnwrap(caseDictionary["crop"] as? [String: Any])
        let crop = CGRect(
            x: CGFloat(number(cropDictionary["origin_x_native_px"])),
            y: CGFloat(number(cropDictionary["origin_y_native_px"])),
            width: CGFloat(number(cropDictionary["width_native_px"])),
            height: CGFloat(number(cropDictionary["height_native_px"]))
        )
        let modelDictionary = try XCTUnwrap(caseDictionary["model"] as? [String: Any])
        let model = CGSize(
            width: CGFloat(number(modelDictionary["width_px"])),
            height: CGFloat(number(modelDictionary["height_px"]))
        )
        return try RetinaCoordinateTransform(
            display: display,
            window: window,
            cropNativePx: crop,
            modelSizePx: model,
            geometryEpoch: epoch
        )
    }

    static func signature(from dictionary: [String: Any]) throws -> CaptureGeometrySignature {
        let data = try JSONSerialization.data(withJSONObject: dictionary)
        return try JSONDecoder().decode(CaptureGeometrySignature.self, from: data)
    }

    static func patchBuffer(from dictionary: [String: Any]) throws -> PatchPixelBuffer {
        let width = integer(dictionary["width"])
        let height = integer(dictionary["height"])
        let rawValues = try XCTUnwrap(dictionary["rgba"] as? [Any])
        let rgba = rawValues.map { value -> UInt8 in
            UInt8(clamping: integer(value))
        }
        return try PatchPixelBuffer(width: width, height: height, rgba: rgba)
    }

    static func snapshot(
        pixels: PatchPixelBuffer,
        geometryEpoch: Int = 3,
        capturedAtMonotonicMs: Int = 10_000,
        maxFrameAgeMs: Int = CaptureTiming.defaultMaxFrameAgeMs,
        rect: CapturePatchRect? = nil
    ) -> CaptureStabilitySnapshot {
        let patchRect = rect ?? CapturePatchRect(
            x: 0,
            y: 0,
            width: Double(pixels.width),
            height: Double(pixels.height)
        )
        return CaptureStabilitySnapshot(
            observationHash: String(repeating: "a", count: 64),
            capturedAtMonotonicMs: capturedAtMonotonicMs,
            maxFrameAgeMs: maxFrameAgeMs,
            geometryEpoch: geometryEpoch,
            displayId: "disp_test",
            frontmostAppBundleId: "com.example.invented.app",
            frontmostWindowId: "win_invented_001",
            focusState: .focused,
            targetPatchRect: patchRect,
            targetPatchHash: pixels.sha256Hex,
            targetPatchLumaMean: pixels.lumaMean,
            patchPixels: pixels
        )
    }

    static func sampleDisplay(
        displayId: String = "disp_test",
        nativeSize: CGSize = CGSize(width: 8, height: 8),
        backingScale: CGFloat = 2,
        origin: CGPoint = .zero
    ) throws -> CaptureDisplayGeometry {
        try CaptureDisplayGeometry(
            displayId: displayId,
            nativeSizePx: nativeSize,
            backingScale: backingScale,
            originGlobalPt: origin,
            isPrimary: true
        )
    }

    static func image(
        width: Int,
        height: Int,
        pixel: PipRGBAPixel = PipRGBAPixel(red: 40, green: 50, blue: 60)
    ) throws -> CGImage {
        try PipRGBAImage(width: width, height: height, pixel: pixel).makeCGImage()
    }

    static func stripedImage(width: Int, height: Int) throws -> CGImage {
        var raster = try PipRGBAImage(
            width: width,
            height: height,
            pixel: PipRGBAPixel(red: 40, green: 50, blue: 60)
        )
        raster.fill(
            rect: CGRect(
                x: 0,
                y: 0,
                width: CGFloat(max(1, width / 2)),
                height: CGFloat(max(1, height / 2))
            ),
            with: PipRGBAPixel(red: 200, green: 210, blue: 220)
        )
        return try raster.makeCGImage()
    }

    static func frame(
        image: CGImage,
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry? = nil,
        crop: CGRect? = nil,
        epoch: GeometryEpoch = GeometryEpoch(3),
        capturedAtMonotonicMs: Int = 1_000,
        maxFrameAgeMs: Int = CaptureTiming.defaultMaxFrameAgeMs,
        frameId: String = "cap_test",
        filterExcludedWindowNumbers: [UInt32] = [],
        absentFromShareableContentWindowNumbers: [UInt32] = []
    ) throws -> PipCapturedFrame {
        let raster = try PipRGBAImage.from(image: image)
        let fullSize = window?.nativeSizePx(backingScale: display.backingScale)
            ?? display.nativeSizePx
        let cropRect = crop ?? CGRect(origin: .zero, size: fullSize)
        let origin = window?.originGlobalPt ?? display.originGlobalPt
        let captureOrigin = CGPoint(
            x: origin.x + cropRect.minX / display.backingScale,
            y: origin.y + cropRect.minY / display.backingScale
        )
        return PipCapturedFrame(
            frameId: frameId,
            target: .display(displayId: display.displayId),
            display: display,
            window: window,
            geometryEpoch: epoch,
            capturedAtMonotonicMs: capturedAtMonotonicMs,
            maxFrameAgeMs: maxFrameAgeMs,
            fullNativeSizePx: fullSize,
            cropRectNativePx: cropRect,
            nativeSizePx: CGSize(width: CGFloat(raster.width), height: CGFloat(raster.height)),
            captureOriginGlobalPt: captureOrigin,
            image: image,
            observationHash: raster.sha256Hex,
            statistics: PipFrameStatisticsSampler.statistics(of: raster),
            maskVersion: SensitiveRegionPolicy.maskVersion,
            maskPlanHash: String(repeating: "b", count: 64),
            maskedRegions: [],
            maskedPixelCount: 0,
            filterExcludedWindowNumbers: filterExcludedWindowNumbers,
            absentFromShareableContentWindowNumbers:
                absentFromShareableContentWindowNumbers,
            permissionStatus: .authorized,
            evidenceClass: PipCaptureEvidence.synthetic
        )
    }

    static func validationInput(
        permission: ScreenRecordingStatus = .authorized,
        capturedAt: Int = 1_000,
        now: Int = 1_100,
        maxAge: Int = CaptureTiming.defaultMaxFrameAgeMs,
        expectedEpoch: GeometryEpoch = GeometryEpoch(3),
        frameEpoch: GeometryEpoch = GeometryEpoch(3),
        statistics: PipFrameStatistics = PipFrameStatistics(
            sampledPixelCount: 64,
            distinctLumaCount: 6,
            lumaMean: 100,
            lumaVariance: 12
        ),
        plan: PipCaptureExclusionPlan = PipCaptureExclusionPlan.make(
            registered: [],
            filterExcluded: [],
            absent: []
        )
    ) -> PipCaptureValidationInput {
        PipCaptureValidationInput(
            permissionStatus: permission,
            capturedAtMonotonicMs: capturedAt,
            nowMonotonicMs: now,
            maxFrameAgeMs: maxAge,
            expectedGeometryEpoch: expectedEpoch,
            frameGeometryEpoch: frameEpoch,
            statistics: statistics,
            exclusionPlan: plan
        )
    }

    static func maskPlan(from decision: SensitiveMaskDecision) throws -> SensitiveMaskPlan {
        if case .mask(let plan) = decision {
            return plan
        }
        throw CaptureTestError.unexpectedDecision
    }

    static func pause(from decision: SensitiveMaskDecision) throws -> SensitiveMaskPause {
        if case .pauseCapture(let pause) = decision {
            return pause
        }
        throw CaptureTestError.unexpectedDecision
    }
}

final class CaptureTestPermissionProbe: ScreenRecordingPermissionProbing {
    var preflightResult: Bool
    var requestResult: Bool
    var platformAvailable: Bool
    private(set) var requestCount = 0

    init(preflight: Bool, request: Bool = false, platform: Bool = true) {
        self.preflightResult = preflight
        self.requestResult = request
        self.platformAvailable = platform
    }

    func preflight() -> Bool {
        preflightResult
    }

    func requestAccess() -> Bool {
        requestCount += 1
        preflightResult = requestResult
        return requestResult
    }

    func isCapturePlatformAvailable() -> Bool {
        platformAvailable
    }
}

final class CaptureTestSecureInputProbe: SecureEventInputProbing {
    var active = false

    func isSecureEventInputEnabled() -> Bool {
        active
    }
}

struct CaptureTestGeometryProvider: PipCaptureGeometryProviding {
    let displayGeometry: CaptureDisplayGeometry
    let windowGeometry: CaptureWindowGeometry?

    func activeDisplay() throws -> CaptureDisplayGeometry {
        displayGeometry
    }

    func display(displayId: String) throws -> CaptureDisplayGeometry {
        displayGeometry
    }

    func window(windowId: String) throws -> CaptureWindowGeometry {
        guard let windowGeometry else {
            throw PipCaptureError.scopedWindowUnavailable(windowId: windowId)
        }
        return windowGeometry
    }
}

final class CaptureTestRawCapturer: PipRawCapturePerforming {
    var image: CGImage
    var capturedAtMonotonicMs: Int
    var filterExcluded: [UInt32]?
    var absent: [UInt32]
    var evidenceClass: String
    var onCapture: (() -> Void)?
    private(set) var receivedCrop: CGRect?
    private(set) var receivedTarget: CaptureTarget?

    init(
        image: CGImage,
        capturedAtMonotonicMs: Int = 1_000,
        filterExcluded: [UInt32]? = nil,
        absent: [UInt32] = [],
        evidenceClass: String = PipCaptureEvidence.synthetic
    ) {
        self.image = image
        self.capturedAtMonotonicMs = capturedAtMonotonicMs
        self.filterExcluded = filterExcluded
        self.absent = absent
        self.evidenceClass = evidenceClass
    }

    func capture(
        target: CaptureTarget,
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry?,
        cropNativePx: CGRect,
        excludedWindowNumbers: [UInt32]
    ) async throws -> PipRawCapture {
        receivedCrop = cropNativePx
        receivedTarget = target
        onCapture?()
        return PipRawCapture(
            image: image,
            capturedAtMonotonicMs: capturedAtMonotonicMs,
            registeredWindowNumbers: excludedWindowNumbers,
            filterExcludedWindowNumbers: filterExcluded ?? excludedWindowNumbers,
            absentFromShareableContentWindowNumbers: absent,
            evidenceClass: evidenceClass
        )
    }
}
