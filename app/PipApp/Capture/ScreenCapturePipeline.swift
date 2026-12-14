// Native ScreenCaptureKit capture pipeline, overlay exclusion and pixel audit (M3·1).
//
// Capture path:
//   permission check (never prompts) → resolve display/window geometry → verify the
//   geometry epoch → resolve every registered Pip window → SCContentFilter →
//   SCScreenshotManager at exact native size → blank/stale/epoch validation →
//   sensitive-region masking → `PipCapturedFrame`.
//
// Overlay exclusion: every registered Pip window that ScreenCaptureKit exposes in
// `SCShareableContent` is passed to `SCContentFilter(display:excludingApplications:
// exceptingWindows:)` (the ticket's `exceptingWindows:` parameter). A window scoped
// capture uses `SCContentFilter(desktopIndependentWindow:)`, which structurally
// captures only the target window. Registered windows absent from shareable content
// are recorded separately: `NSWindow.sharingType` alone is NOT proof, so a
// disposable-native pixel audit is still required before claiming the L0 bar or
// inspector never appears.
// Verification class: this file compiles only on macOS 14+ with ScreenCaptureKit.
// It is unverified on linux-x64; see AGENTS.md. No test here grants a permission.

import CoreGraphics
import Foundation

#if canImport(AppKit)
import AppKit
#endif

#if canImport(ScreenCaptureKit)
import ScreenCaptureKit
#if canImport(CoreVideo)
import CoreVideo
#endif
#endif

// MARK: - Typed capture errors

public enum PipCaptureError: Error, Equatable, CustomStringConvertible {
    case unauthorized(ScreenRecordingStatus)
    case permissionRevokedMidRun
    case blankFrame
    case staleFrame(ageMs: Int, maxFrameAgeMs: Int)
    case geometryEpochMismatch(expected: Int, actual: Int)
    case exclusionIncomplete(missingWindowNumbers: [UInt32])
    case exclusionPlanInconsistent(unexpectedWindowNumbers: [UInt32])
    case scopedWindowUnavailable(windowId: String)
    case displayUnavailable(displayId: String)
    case scopedWindowIsPipOverlay(windowNumber: UInt32)
    case unexpectedImageSize(expected: CGSize, actual: CGSize)
    case captureFailed(String)
    case sensitiveContentUnprotected(reason: String)
    case unsupportedPlatform
    case invalidRequest(String)

    public var description: String {
        switch self {
        case .unauthorized(let status):
            return "screen capture is not authorized (status \(status.rawValue))"
        case .permissionRevokedMidRun:
            return "screen recording permission was revoked during the run"
        case .blankFrame:
            return "captured frame is blank"
        case .staleFrame(let ageMs, let maxFrameAgeMs):
            return "captured frame is stale: \(ageMs) ms old (maximum \(maxFrameAgeMs) ms)"
        case .geometryEpochMismatch(let expected, let actual):
            return "geometry epoch changed: expected \(expected), current \(actual)"
        case .exclusionIncomplete(let numbers):
            return "capture exclusion is incomplete for windows \(numbers)"
        case .exclusionPlanInconsistent(let numbers):
            return "capture exclusion reported unregistered windows \(numbers)"
        case .scopedWindowUnavailable(let windowId):
            return "scoped window \(windowId) is not available"
        case .displayUnavailable(let displayId):
            return "display \(displayId) is not available"
        case .scopedWindowIsPipOverlay(let windowNumber):
            return "window \(windowNumber) is a Pip overlay and cannot be a capture target"
        case .unexpectedImageSize(let expected, let actual):
            return "capture size \(actual) is not the requested native size \(expected)"
        case .captureFailed(let detail):
            return "capture failed: \(detail)"
        case .sensitiveContentUnprotected(let reason):
            return "capture paused because sensitive content could not be protected: \(reason)"
        case .unsupportedPlatform:
            return "ScreenCaptureKit capture is unavailable on this platform"
        case .invalidRequest(let detail):
            return "invalid capture request: \(detail)"
        }
    }
}

public enum PipCaptureEvidence {
    public static let synthetic =
        "synthetic automated capture with an injected raw capturer; no native screen was read"
    public static let disposableNative =
        "already-authorized disposable-native ScreenCaptureKit capture; pixel exclusion still needs the sentinel audit"
}

// MARK: - Request and target

public enum CaptureTarget: Codable, Equatable {
    case activeDisplay
    case display(displayId: String)
    case window(windowId: String)

    public var captureScope: ScreenRecordingCaptureScope {
        switch self {
        case .activeDisplay: return .activeDisplay
        case .display: return .chosenDisplay
        case .window: return .scopedWindow
        }
    }

    public var displayId: String? {
        if case .display(let displayId) = self { return displayId }
        return nil
    }

    public var windowId: String? {
        if case .window(let windowId) = self { return windowId }
        return nil
    }
}

public struct PipCaptureRequest: Equatable {
    public let target: CaptureTarget
    public let geometryEpoch: GeometryEpoch
    public let maxFrameAgeMs: Int
    /// Crop in native pixels of the display or scoped window. Nil captures the full
    /// display/window at native resolution.
    public let cropNativePx: CGRect?

    public init(
        target: CaptureTarget,
        geometryEpoch: GeometryEpoch,
        maxFrameAgeMs: Int = CaptureTiming.defaultMaxFrameAgeMs,
        cropNativePx: CGRect? = nil
    ) {
        self.target = target
        self.geometryEpoch = geometryEpoch
        self.maxFrameAgeMs = maxFrameAgeMs
        self.cropNativePx = cropNativePx
    }

    public func validate() throws {
        guard maxFrameAgeMs > 0, maxFrameAgeMs <= CaptureTiming.maximumFrameAgeMs else {
            throw PipCaptureError.invalidRequest(
                "maxFrameAgeMs must be within 1...\(CaptureTiming.maximumFrameAgeMs)"
            )
        }
        if let cropNativePx {
            guard cropNativePx.width > 0, cropNativePx.height > 0,
                  cropNativePx.minX >= 0, cropNativePx.minY >= 0 else {
                throw PipCaptureError.invalidRequest(
                    "cropNativePx must have a non-negative origin and positive size"
                )
            }
        }
    }
}

// MARK: - Geometry and raw-capture seams

public protocol PipCaptureGeometryProviding {
    func activeDisplay() throws -> CaptureDisplayGeometry
    func display(displayId: String) throws -> CaptureDisplayGeometry
    func window(windowId: String) throws -> CaptureWindowGeometry
}

public struct PipRawCapture {
    public let image: CGImage
    public let capturedAtMonotonicMs: Int
    /// Registration snapshot the capturer received.
    public let registeredWindowNumbers: [UInt32]
    /// Registered Pip windows actually passed to `SCContentFilter`.
    public let filterExcludedWindowNumbers: [UInt32]
    /// Registered Pip windows absent from `SCShareableContent`; ScreenCaptureKit
    /// cannot include them in a frame, but this is recorded rather than claimed as
    /// proof-by-registration.
    public let absentFromShareableContentWindowNumbers: [UInt32]
    public let evidenceClass: String
}

public protocol PipRawCapturePerforming {
    func capture(
        target: CaptureTarget,
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry?,
        cropNativePx: CGRect,
        excludedWindowNumbers: [UInt32]
    ) async throws -> PipRawCapture
}

// MARK: - Exclusion plan and audit

public enum PipCaptureExclusionPolicy {
    /// Registration, frames and `NSWindow.sharingType` are not pixel proof.
    public static let sharingTypeIsNotProof = true
    public static let proofNote =
        "NSWindow.sharingType alone is not proof. Exclusion needs an SCContentFilter "
        + "built from the registry and a captured-pixel sentinel audit on a disposable native surface."
}

public struct PipCaptureExclusionPlan: Equatable {
    public let registeredWindowNumbers: [UInt32]
    public let filterExcludedWindowNumbers: [UInt32]
    public let absentFromShareableContentWindowNumbers: [UInt32]
    public let unexpectedWindowNumbers: [UInt32]

    public var missingWindowNumbers: [UInt32] {
        let covered = Set(filterExcludedWindowNumbers)
            .union(absentFromShareableContentWindowNumbers)
        return registeredWindowNumbers.filter { !covered.contains($0) }
    }

    public var isComplete: Bool {
        missingWindowNumbers.isEmpty && unexpectedWindowNumbers.isEmpty
    }

    public static func make(
        registered: [UInt32],
        filterExcluded: [UInt32],
        absent: [UInt32]
    ) -> PipCaptureExclusionPlan {
        let normalizedRegistered = Array(Set(registered)).sorted()
        let normalizedExcluded = Array(Set(filterExcluded)).sorted()
        let normalizedAbsent = Array(Set(absent)).sorted()
        let registeredSet = Set(normalizedRegistered)
        let unexpected = Array(
            Set(normalizedExcluded).union(normalizedAbsent).subtracting(registeredSet)
        ).sorted()
        return PipCaptureExclusionPlan(
            registeredWindowNumbers: normalizedRegistered,
            filterExcludedWindowNumbers: normalizedExcluded,
            absentFromShareableContentWindowNumbers: normalizedAbsent,
            unexpectedWindowNumbers: unexpected
        )
    }

    public static func make(
        registry: PipCaptureExclusionRegistry,
        filterExcluded: [UInt32],
        absent: [UInt32]
    ) -> PipCaptureExclusionPlan {
        make(registered: registry.windowNumbers(), filterExcluded: filterExcluded, absent: absent)
    }
}

// MARK: - Frame validation

public struct PipCaptureValidationInput {
    public let permissionStatus: ScreenRecordingStatus
    public let capturedAtMonotonicMs: Int
    public let nowMonotonicMs: Int
    public let maxFrameAgeMs: Int
    public let expectedGeometryEpoch: GeometryEpoch
    public let frameGeometryEpoch: GeometryEpoch
    public let statistics: PipFrameStatistics
    public let exclusionPlan: PipCaptureExclusionPlan
}

public enum PipCaptureValidator {
    /// Reject unauthorized, future/blank/stale or geometry-mismatched frames before
    /// any caller sees them. Errors are typed so the operator can recover.
    public static func validate(_ input: PipCaptureValidationInput) throws {
        switch input.permissionStatus {
        case .authorized:
            break
        case .revokedMidRun:
            throw PipCaptureError.permissionRevokedMidRun
        case .notDetermined, .denied, .unavailable:
            throw PipCaptureError.unauthorized(input.permissionStatus)
        }

        guard input.maxFrameAgeMs > 0 else {
            throw PipCaptureError.invalidRequest("maxFrameAgeMs must be positive")
        }
        guard input.capturedAtMonotonicMs >= 0,
              input.nowMonotonicMs >= input.capturedAtMonotonicMs else {
            throw PipCaptureError.invalidRequest(
                "captured_at_monotonic_ms cannot be in the future"
            )
        }
        let ageMs = input.nowMonotonicMs - input.capturedAtMonotonicMs
        if ageMs > input.maxFrameAgeMs {
            throw PipCaptureError.staleFrame(
                ageMs: ageMs,
                maxFrameAgeMs: input.maxFrameAgeMs
            )
        }
        if input.statistics.isBlank {
            throw PipCaptureError.blankFrame
        }
        if input.frameGeometryEpoch != input.expectedGeometryEpoch {
            throw PipCaptureError.geometryEpochMismatch(
                expected: input.expectedGeometryEpoch.value,
                actual: input.frameGeometryEpoch.value
            )
        }
        if !input.exclusionPlan.isComplete {
            throw PipCaptureError.exclusionIncomplete(
                missingWindowNumbers: input.exclusionPlan.missingWindowNumbers
            )
        }
    }
}

// MARK: - Captured frame

public struct PipCapturedFrame {
    public let frameId: String
    public let target: CaptureTarget
    public let display: CaptureDisplayGeometry
    public let window: CaptureWindowGeometry?
    public let geometryEpoch: GeometryEpoch
    public let capturedAtMonotonicMs: Int
    public let maxFrameAgeMs: Int
    public let fullNativeSizePx: CGSize
    public let cropRectNativePx: CGRect
    /// Dimensions of the returned image (the crop).
    public let nativeSizePx: CGSize
    /// Global desktop point of the returned image's top-left pixel.
    public let captureOriginGlobalPt: CGPoint
    public let image: CGImage
    /// SHA-256 of the masked RGBA pixels; this is the observation hash an M0·1
    /// proposal binds.
    public let observationHash: String
    /// Statistics of the raw captured frame before masking, so a full mask cannot
    /// masquerade as a legitimate blank screen.
    public let statistics: PipFrameStatistics
    public let maskVersion: String
    public let maskPlanHash: String
    public let maskedRegions: [SensitiveRegionMask]
    public let maskedPixelCount: Int
    public let filterExcludedWindowNumbers: [UInt32]
    public let absentFromShareableContentWindowNumbers: [UInt32]
    public let permissionStatus: ScreenRecordingStatus
    public let evidenceClass: String

    /// Convert a global desktop rect into this frame's top-left-origin pixel space.
    public func capturePixelRect(forGlobalRect rect: CGRect) -> CGRect? {
        guard display.backingScale > 0 else { return nil }
        let pixelRect = CGRect(
            x: (rect.minX - captureOriginGlobalPt.x) * display.backingScale,
            y: (rect.minY - captureOriginGlobalPt.y) * display.backingScale,
            width: rect.width * display.backingScale,
            height: rect.height * display.backingScale
        )
        let clipped = pixelRect.intersection(CGRect(origin: .zero, size: nativeSizePx))
        guard !clipped.isNull, clipped.width > 0, clipped.height > 0 else { return nil }
        return clipped
    }

    /// Exact transform for a preprocessed model input derived from this capture.
    public func coordinateTransform(modelSizePx: CGSize) throws -> RetinaCoordinateTransform {
        try RetinaCoordinateTransform(
            display: display,
            window: window,
            cropNativePx: cropRectNativePx,
            modelSizePx: modelSizePx,
            geometryEpoch: geometryEpoch
        )
    }
}

// MARK: - Pipeline

public final class PipCapturePipeline {
    private let permissionController: ScreenRecordingPermissionController
    private let exclusionRegistry: PipCaptureExclusionRegistry
    private let geometryProvider: PipCaptureGeometryProviding
    private let epochTracker: GeometryEpochTracker
    private let rawCapturer: PipRawCapturePerforming
    private let secureEventInputProbe: SecureEventInputProbing
    private let secureFieldLocator: SecureFieldLocating
    private let accessibilityProvider: () -> AccessibilityAvailability
    private let userExcludedRegionsProvider: () -> [CGRect]
    private let clock: () -> Int
    private let frameIdProvider: () -> String

    public init(
        permissionController: ScreenRecordingPermissionController,
        exclusionRegistry: PipCaptureExclusionRegistry,
        geometryProvider: PipCaptureGeometryProviding,
        epochTracker: GeometryEpochTracker,
        rawCapturer: PipRawCapturePerforming,
        secureEventInputProbe: SecureEventInputProbing = SystemSecureEventInputProbe(),
        secureFieldLocator: SecureFieldLocating? = nil,
        accessibilityProvider: @escaping () -> AccessibilityAvailability = { .notDetermined },
        userExcludedRegionsProvider: @escaping () -> [CGRect] = { [] },
        clock: @escaping () -> Int = PipCaptureClock.monotonicMilliseconds,
        frameIdProvider: @escaping () -> String = PipCaptureClock.uniqueFrameId
    ) {
        self.permissionController = permissionController
        self.exclusionRegistry = exclusionRegistry
        self.geometryProvider = geometryProvider
        self.epochTracker = epochTracker
        self.rawCapturer = rawCapturer
        self.secureEventInputProbe = secureEventInputProbe
        #if canImport(ApplicationServices)
        self.secureFieldLocator = secureFieldLocator ?? PipAXSecureTextFieldLocator()
        #else
        self.secureFieldLocator = secureFieldLocator ?? PipUnavailableSecureFieldLocator()
        #endif
        self.accessibilityProvider = accessibilityProvider
        self.userExcludedRegionsProvider = userExcludedRegionsProvider
        self.clock = clock
        self.frameIdProvider = frameIdProvider
    }

    /// Capture one frame at native resolution. Every error path returns no pixels.
    public func capture(_ request: PipCaptureRequest) async throws -> PipCapturedFrame {
        try request.validate()

        let statusBefore = permissionController.refresh()
        guard statusBefore == .authorized else {
            if statusBefore == .revokedMidRun {
                throw PipCaptureError.permissionRevokedMidRun
            }
            throw PipCaptureError.unauthorized(statusBefore)
        }

        let (display, window) = try resolveGeometry(for: request.target)
        guard epochTracker.current == request.geometryEpoch else {
            throw PipCaptureError.geometryEpochMismatch(
                expected: request.geometryEpoch.value,
                actual: epochTracker.current.value
            )
        }

        if let window, let windowNumber = window.windowNumber,
           exclusionRegistry.isRegistered(windowNumber: windowNumber) {
            throw PipCaptureError.scopedWindowIsPipOverlay(windowNumber: windowNumber)
        }
        if let windowId = request.target.windowId, let windowNumber = UInt32(windowId),
           exclusionRegistry.isRegistered(windowNumber: windowNumber) {
            throw PipCaptureError.scopedWindowIsPipOverlay(windowNumber: windowNumber)
        }

        let fullNativeSize = window.map {
            $0.nativeSizePx(backingScale: display.backingScale)
        } ?? display.nativeSizePx
        let fullNativeBounds = CGRect(origin: .zero, size: fullNativeSize)
        let requestedCrop = request.cropNativePx ?? fullNativeBounds
        guard requestedCrop.minX >= -1e-9, requestedCrop.minY >= -1e-9,
              requestedCrop.maxX <= fullNativeSize.width + 1e-6,
              requestedCrop.maxY <= fullNativeSize.height + 1e-6 else {
            throw PipCaptureError.invalidRequest(
                "crop \(requestedCrop) extends outside the native capture bounds \(fullNativeBounds)"
            )
        }
        // A capture region is expanded outward to whole native pixels. This is the
        // documented <=0.5 native-px rounding policy: the target is never clipped, and
        // the returned image dimensions always equal the recorded crop exactly.
        let crop = PipPixelRegionMath.integralRect(
            requestedCrop,
            clippedTo: fullNativeBounds
        ) ?? requestedCrop

        let registeredWindowNumbers = exclusionRegistry.windowNumbers()
        permissionController.recordCaptureScope(
            captureScope: request.target.captureScope,
            displayId: display.displayId,
            windowId: window?.windowId
        )
        defer { permissionController.clearCaptureScope() }

        let raw: PipRawCapture
        do {
            raw = try await rawCapturer.capture(
                target: request.target,
                display: display,
                window: window,
                cropNativePx: crop,
                excludedWindowNumbers: registeredWindowNumbers
            )
        } catch let error as PipCaptureError {
            throw error
        } catch {
            throw PipCaptureError.captureFailed("\(error)")
        }

        let statusAfter = permissionController.refresh()
        guard statusAfter == .authorized else {
            if statusAfter == .revokedMidRun {
                throw PipCaptureError.permissionRevokedMidRun
            }
            throw PipCaptureError.unauthorized(statusAfter)
        }
        guard epochTracker.current == request.geometryEpoch else {
            throw PipCaptureError.geometryEpochMismatch(
                expected: request.geometryEpoch.value,
                actual: epochTracker.current.value
            )
        }

        guard raw.registeredWindowNumbers.sorted() == registeredWindowNumbers.sorted() else {
            throw PipCaptureError.exclusionPlanInconsistent(
                unexpectedWindowNumbers: raw.registeredWindowNumbers
            )
        }
        let exclusionPlan = PipCaptureExclusionPlan.make(
            registered: raw.registeredWindowNumbers,
            filterExcluded: raw.filterExcludedWindowNumbers,
            absent: raw.absentFromShareableContentWindowNumbers
        )
        guard exclusionPlan.unexpectedWindowNumbers.isEmpty else {
            throw PipCaptureError.exclusionPlanInconsistent(
                unexpectedWindowNumbers: exclusionPlan.unexpectedWindowNumbers
            )
        }
        guard exclusionPlan.missingWindowNumbers.isEmpty else {
            throw PipCaptureError.exclusionIncomplete(
                missingWindowNumbers: exclusionPlan.missingWindowNumbers
            )
        }

        let raster: PipRGBAImage
        do {
            raster = try PipRGBAImage.from(image: raw.image)
        } catch {
            throw PipCaptureError.captureFailed("captured image could not be read: \(error)")
        }
        let expectedSize = CGSize(
            width: NativePixelRounding.round(crop.width),
            height: NativePixelRounding.round(crop.height)
        )
        guard CGFloat(raster.width) == expectedSize.width,
              CGFloat(raster.height) == expectedSize.height else {
            throw PipCaptureError.unexpectedImageSize(
                expected: expectedSize,
                actual: CGSize(width: CGFloat(raster.width), height: CGFloat(raster.height))
            )
        }

        let statistics = PipFrameStatisticsSampler.statistics(of: raster)
        try PipCaptureValidator.validate(
            PipCaptureValidationInput(
                permissionStatus: statusAfter,
                capturedAtMonotonicMs: raw.capturedAtMonotonicMs,
                nowMonotonicMs: clock(),
                maxFrameAgeMs: request.maxFrameAgeMs,
                expectedGeometryEpoch: request.geometryEpoch,
                frameGeometryEpoch: epochTracker.current,
                statistics: statistics,
                exclusionPlan: exclusionPlan
            )
        )

        let captureOrigin = CGPoint(
            x: (window?.originGlobalPt ?? display.originGlobalPt).x
                + crop.minX / display.backingScale,
            y: (window?.originGlobalPt ?? display.originGlobalPt).y
                + crop.minY / display.backingScale
        )
        let captureBounds = CGRect(
            origin: captureOrigin,
            size: CGSize(
                width: crop.width / display.backingScale,
                height: crop.height / display.backingScale
            )
        )
        let accessibility = accessibilityProvider()
        let secureFields = accessibility.isAuthorized
            ? secureFieldLocator.secureFields(
                inGlobalBounds: captureBounds,
                accessibility: accessibility
            )
            : []
        let maskRequest = SensitiveMaskRequest(
            captureOriginGlobalPt: captureOrigin,
            backingScale: display.backingScale,
            captureSizePx: CGSize(width: CGFloat(raster.width), height: CGFloat(raster.height)),
            accessibility: accessibility,
            secureEventInputActive: secureEventInputProbe.isSecureEventInputEnabled(),
            secureFields: secureFields,
            userExcludedGlobalPt: userExcludedRegionsProvider()
        )

        let masked: MaskedCapture
        switch SensitiveMaskPolicy.decide(maskRequest) {
        case .pauseCapture(let pause):
            throw PipCaptureError.sensitiveContentUnprotected(reason: pause.message)
        case .mask(let maskPlan):
            do {
                masked = try SensitiveRegionMasker.apply(plan: maskPlan, to: raw.image)
            } catch {
                throw PipCaptureError.captureFailed("sensitive masking failed: \(error)")
            }
        }
        if !maskRequest.secureEventInputActive,
           secureEventInputProbe.isSecureEventInputEnabled() {
            throw PipCaptureError.sensitiveContentUnprotected(
                reason: "secure input became active after masking; the frame was discarded"
            )
        }

        return PipCapturedFrame(
            frameId: frameIdProvider(),
            target: request.target,
            display: display,
            window: window,
            geometryEpoch: request.geometryEpoch,
            capturedAtMonotonicMs: raw.capturedAtMonotonicMs,
            maxFrameAgeMs: request.maxFrameAgeMs,
            fullNativeSizePx: fullNativeSize,
            cropRectNativePx: crop,
            nativeSizePx: CGSize(
                width: CGFloat(masked.raster.width),
                height: CGFloat(masked.raster.height)
            ),
            captureOriginGlobalPt: captureOrigin,
            image: masked.image,
            observationHash: masked.raster.sha256Hex,
            statistics: statistics,
            maskVersion: masked.maskVersion,
            maskPlanHash: masked.maskPlanHash,
            maskedRegions: masked.maskedRegions,
            maskedPixelCount: masked.maskedPixelCount,
            filterExcludedWindowNumbers: exclusionPlan.filterExcludedWindowNumbers,
            absentFromShareableContentWindowNumbers:
                exclusionPlan.absentFromShareableContentWindowNumbers,
            permissionStatus: statusAfter,
            evidenceClass: raw.evidenceClass
        )
    }

    private func resolveGeometry(
        for target: CaptureTarget
    ) throws -> (display: CaptureDisplayGeometry, window: CaptureWindowGeometry?) {
        switch target {
        case .activeDisplay:
            return (try geometryProvider.activeDisplay(), nil)
        case .display(let displayId):
            return (try geometryProvider.display(displayId: displayId), nil)
        case .window(let windowId):
            let window = try geometryProvider.window(windowId: windowId)
            let display = try geometryProvider.display(displayId: window.displayId)
            return (display, window)
        }
    }
}

// MARK: - Pixel-exclusion audit

public struct PipExclusionSentinel: Equatable {
    public let red: UInt8
    public let green: UInt8
    public let blue: UInt8
    public let tolerance: Int

    public init(red: UInt8, green: UInt8, blue: UInt8, tolerance: Int) {
        self.red = red
        self.green = green
        self.blue = blue
        self.tolerance = tolerance
    }

    /// Magenta key color for a disposable-native window that must never appear.
    public static let disposableNativeMagenta = PipExclusionSentinel(
        red: 255,
        green: 0,
        blue: 255,
        tolerance: 4
    )

    public func matches(_ pixel: PipRGBAPixel) -> Bool {
        abs(Int(pixel.red) - Int(red)) <= tolerance
            && abs(Int(pixel.green) - Int(green)) <= tolerance
            && abs(Int(pixel.blue) - Int(blue)) <= tolerance
    }
}

public enum PipExclusionAuditStatus: String, Codable, Equatable {
    case outsideCapture = "outside_capture"
    case sampledClear = "sampled_clear"
    case sentinelFound = "sentinel_found"
    case unsampleable = "unsampleable"
}

public struct PipExclusionAuditRegion: Equatable {
    public let windowNumber: UInt32
    public let role: PipWindowRole
    public let frameGlobalPt: CGRect
    public let pixelRect: CGRect?
    public let sampledPixels: Int
    public let sentinelPixels: Int
    public let status: PipExclusionAuditStatus

    public var passed: Bool {
        status == .outsideCapture || status == .sampledClear
    }
}

public struct PipExclusionAuditReport: Equatable {
    public let frameId: String
    public let geometryEpoch: Int
    public let regions: [PipExclusionAuditRegion]
    public let totalSampledPixels: Int
    public let totalSentinelPixels: Int
    public let passes: Bool
    public let evidenceClass: String
    public let note: String
}

public enum PipPixelExclusionAudit {
    /// Sample the captured pixels where every registered Pip window would have been.
    ///
    /// The caller paints a sentinel color into each disposable Pip surface before the
    /// capture. No sentinel pixel inside an in-bounds region is evidence that the
    /// filter excluded that surface. A region outside the capture, or no intersecting
    /// region at all, is reported honestly as vacuous rather than a pass.
    public static func audit(
        frame: PipCapturedFrame,
        registry: PipCaptureExclusionRegistry,
        sentinel: PipExclusionSentinel = .disposableNativeMagenta,
        maxSamplesPerRegion: Int = 1_024
    ) throws -> PipExclusionAuditReport {
        let raster = try PipRGBAImage.from(image: frame.image)
        var regions: [PipExclusionAuditRegion] = []
        var totalSampled = 0
        var totalSentinel = 0

        for window in registry.snapshot() {
            guard let pixelRect = frame.capturePixelRect(forGlobalRect: window.frame) else {
                regions.append(
                    PipExclusionAuditRegion(
                        windowNumber: window.windowNumber,
                        role: window.role,
                        frameGlobalPt: window.frame,
                        pixelRect: nil,
                        sampledPixels: 0,
                        sentinelPixels: 0,
                        status: .outsideCapture
                    )
                )
                continue
            }
            guard let integral = PipPixelRegionMath.integralRect(
                pixelRect,
                clippedTo: raster.bounds
            ) else {
                regions.append(
                    PipExclusionAuditRegion(
                        windowNumber: window.windowNumber,
                        role: window.role,
                        frameGlobalPt: window.frame,
                        pixelRect: nil,
                        sampledPixels: 0,
                        sentinelPixels: 0,
                        status: .unsampleable
                    )
                )
                continue
            }
            let budget = max(1, maxSamplesPerRegion)
            let area = max(1, Int(integral.width * integral.height))
            let step = max(1, Int((Double(area) / Double(budget)).squareRoot().rounded(.up)))
            var sampled = 0
            var found = 0
            var y = Int(integral.minY)
            while y < Int(integral.maxY), sampled < budget {
                var x = Int(integral.minX)
                while x < Int(integral.maxX), sampled < budget {
                    if let pixel = raster.pixel(x: x, y: y) {
                        sampled += 1
                        if sentinel.matches(pixel) {
                            found += 1
                        }
                    }
                    x += step
                }
                y += step
            }
            let status: PipExclusionAuditStatus
            if sampled == 0 {
                status = .unsampleable
            } else if found > 0 {
                status = .sentinelFound
            } else {
                status = .sampledClear
            }
            regions.append(
                PipExclusionAuditRegion(
                    windowNumber: window.windowNumber,
                    role: window.role,
                    frameGlobalPt: window.frame,
                    pixelRect: integral,
                    sampledPixels: sampled,
                    sentinelPixels: found,
                    status: status
                )
            )
            totalSampled += sampled
            totalSentinel += found
        }

        let inBounds = regions.filter { $0.status != .outsideCapture }
        let passes = totalSentinel == 0
            && !inBounds.isEmpty
            && inBounds.allSatisfy { $0.status == .sampledClear }
        let note: String
        if inBounds.isEmpty {
            note =
                "vacuous audit: no registered Pip window intersected this frame, so exclusion "
                + "cannot be inferred from these pixels."
        } else {
            note =
                "sentinel-absence audit over \(inBounds.count) in-bounds Pip region(s). "
                + "This verifies only the sampled pixels and requires the sentinel to have been "
                + "visible at capture time. " + PipCaptureExclusionPolicy.proofNote
        }
        return PipExclusionAuditReport(
            frameId: frame.frameId,
            geometryEpoch: frame.geometryEpoch.value,
            regions: regions,
            totalSampledPixels: totalSampled,
            totalSentinelPixels: totalSentinel,
            passes: passes,
            evidenceClass: frame.evidenceClass,
            note: note
        )
    }
}

// MARK: - System geometry provider

public struct PipSystemCaptureGeometryProvider: PipCaptureGeometryProviding {
    public init() {}

    public func activeDisplay() throws -> CaptureDisplayGeometry {
        #if os(macOS)
        // Prefer the display containing the frontmost app's focused window. If Pip
        // itself is frontmost, or no window can be read, fall back to the main
        // display. M3·2 still owns authoritative focus verification before dispatch.
        if let frontmost = try? frontmostDisplay() {
            return frontmost
        }
        return try displayGeometry(displayId: String(CGMainDisplayID()))
        #else
        throw PipCaptureError.unsupportedPlatform
        #endif
    }

    public func display(displayId: String) throws -> CaptureDisplayGeometry {
        #if os(macOS)
        guard let number = UInt32(displayId) else {
            throw PipCaptureError.displayUnavailable(displayId: displayId)
        }
        return try displayGeometry(displayId: displayId, number: number)
        #else
        throw PipCaptureError.unsupportedPlatform
        #endif
    }

    public func window(windowId: String) throws -> CaptureWindowGeometry {
        #if os(macOS)
        guard let number = UInt32(windowId) else {
            throw PipCaptureError.scopedWindowUnavailable(windowId: windowId)
        }
        let infos = CGWindowListCopyWindowInfo(
            CGWindowListOption.optionOnScreenOnly.union(.excludeDesktopElements),
            kCGNullWindowID
        ) as? [[String: Any]] ?? []
        guard let info = infos.first(where: {
            ($0[kCGWindowNumber as String] as? NSNumber)?.uint32Value == number
        }) else {
            throw PipCaptureError.scopedWindowUnavailable(windowId: windowId)
        }
        guard let rawBounds = info[kCGWindowBounds as String] as? [String: Any],
              let boundsX = (rawBounds["X"] as? NSNumber)?.doubleValue,
              let boundsY = (rawBounds["Y"] as? NSNumber)?.doubleValue,
              let boundsWidth = (rawBounds["Width"] as? NSNumber)?.doubleValue,
              let boundsHeight = (rawBounds["Height"] as? NSNumber)?.doubleValue else {
            throw PipCaptureError.scopedWindowUnavailable(windowId: windowId)
        }
        let bounds = CGRect(
            x: CGFloat(boundsX),
            y: CGFloat(boundsY),
            width: CGFloat(boundsWidth),
            height: CGFloat(boundsHeight)
        )
        let center = CGPoint(x: bounds.midX, y: bounds.midY)
        let display = try displayContaining(point: center)
        return try CaptureWindowGeometry(
            windowId: windowId,
            windowNumber: number,
            displayId: display.displayId,
            originGlobalPt: bounds.origin,
            sizePt: bounds.size
        )
        #else
        throw PipCaptureError.unsupportedPlatform
        #endif
    }

    #if os(macOS)
    private func frontmostDisplay() throws -> CaptureDisplayGeometry? {
        #if canImport(AppKit)
        guard let application = NSWorkspace.shared.frontmostApplication,
              application.processIdentifier != ProcessInfo.processInfo.processIdentifier else {
            return nil
        }
        let infos = CGWindowListCopyWindowInfo(
            CGWindowListOption.optionOnScreenOnly.union(.excludeDesktopElements),
            kCGNullWindowID
        ) as? [[String: Any]] ?? []
        let match = infos.first { info in
            let layer = (info[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
            let owner = (info[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value ?? -1
            return layer == 0 && owner == application.processIdentifier
        }
        guard let rawBounds = match?[kCGWindowBounds as String] as? [String: Any],
              let boundsX = (rawBounds["X"] as? NSNumber)?.doubleValue,
              let boundsY = (rawBounds["Y"] as? NSNumber)?.doubleValue,
              let boundsWidth = (rawBounds["Width"] as? NSNumber)?.doubleValue,
              let boundsHeight = (rawBounds["Height"] as? NSNumber)?.doubleValue else {
            return nil
        }
        return try displayContaining(
            point: CGPoint(
                x: CGFloat(boundsX + boundsWidth / 2),
                y: CGFloat(boundsY + boundsHeight / 2)
            )
        )
        #else
        return nil
        #endif
    }

    private func displayGeometry(
        displayId: String,
        number: UInt32? = nil
    ) throws -> CaptureDisplayGeometry {
        let displayNumber = number ?? UInt32(displayId) ?? CGMainDisplayID()
        let bounds = CGDisplayBounds(displayNumber)
        let pixelsWide = CGDisplayPixelsWide(displayNumber)
        let pixelsHigh = CGDisplayPixelsHigh(displayNumber)
        guard bounds.width > 0, bounds.height > 0, pixelsWide > 0, pixelsHigh > 0 else {
            throw PipCaptureError.displayUnavailable(displayId: displayId)
        }
        let scale = CGFloat(pixelsWide) / bounds.width
        return try CaptureDisplayGeometry(
            displayId: displayId,
            nativeSizePx: CGSize(width: CGFloat(pixelsWide), height: CGFloat(pixelsHigh)),
            backingScale: scale,
            originGlobalPt: bounds.origin,
            isPrimary: CGDisplayIsMain(displayNumber) != 0
        )
    }

    private func displayContaining(point: CGPoint) throws -> CaptureDisplayGeometry {
        var count: UInt32 = 0
        guard CGGetActiveDisplayList(0, nil, &count) == .success, count > 0 else {
            throw PipCaptureError.displayUnavailable(displayId: "active")
        }
        var identifiers = [CGDirectDisplayID](repeating: 0, count: Int(count))
        var actualCount = count
        guard CGGetActiveDisplayList(count, &identifiers, &actualCount) == .success else {
            throw PipCaptureError.displayUnavailable(displayId: "active")
        }
        for identifier in identifiers.prefix(Int(actualCount)) {
            if CGDisplayBounds(identifier).contains(point) {
                return try displayGeometry(displayId: String(identifier), number: identifier)
            }
        }
        throw PipCaptureError.displayUnavailable(displayId: "containing-window")
    }
    #endif
}

// MARK: - ScreenCaptureKit capturer

#if canImport(ScreenCaptureKit)
@available(macOS 14.0, *)
public final class PipScreenCaptureKitCapturer: PipRawCapturePerforming {
    private let clock: () -> Int

    public init(clock: @escaping () -> Int = PipCaptureClock.monotonicMilliseconds) {
        self.clock = clock
    }

    public func capture(
        target: CaptureTarget,
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry?,
        cropNativePx: CGRect,
        excludedWindowNumbers: [UInt32]
    ) async throws -> PipRawCapture {
        let content: SCShareableContent
        do {
            content = try await SCShareableContent.excludingDesktopWindows(
                false,
                onScreenWindowsOnly: false
            )
        } catch {
            throw PipCaptureError.captureFailed("SCShareableContent failed: \(error)")
        }

        let resolved = resolveExclusions(
            numbers: excludedWindowNumbers,
            in: content
        )

        let filter: SCContentFilter
        let outputSize: CGSize
        switch target {
        case .activeDisplay, .display:
            guard let displayNumber = UInt32(display.displayId),
                  let scDisplay = content.displays.first(where: {
                      UInt32($0.displayID) == displayNumber
                  }) else {
                throw PipCaptureError.displayUnavailable(displayId: display.displayId)
            }
            filter = SCContentFilter(
                display: scDisplay,
                excludingApplications: [],
                exceptingWindows: resolved.windows
            )
            outputSize = display.nativeSizePx
        case .window(let windowId):
            guard let scWindow = content.windows.first(where: {
                String($0.windowID) == windowId
            }) else {
                throw PipCaptureError.scopedWindowUnavailable(windowId: windowId)
            }
            let windowNumber = UInt32(scWindow.windowID)
            if excludedWindowNumbers.contains(windowNumber) {
                throw PipCaptureError.scopedWindowIsPipOverlay(windowNumber: windowNumber)
            }
            filter = SCContentFilter(desktopIndependentWindow: scWindow)
            outputSize = window?.nativeSizePx(backingScale: display.backingScale)
                ?? display.nativeSizePx
        }

        let configuration = SCStreamConfiguration()
        // `sourceRect` is in display/window points; the requested crop arrives in
        // native pixels so the transform is exact before it reaches ScreenCaptureKit.
        configuration.sourceRect = CGRect(
            x: cropNativePx.minX / display.backingScale,
            y: cropNativePx.minY / display.backingScale,
            width: cropNativePx.width / display.backingScale,
            height: cropNativePx.height / display.backingScale
        )
        configuration.width = Int(NativePixelRounding.round(cropNativePx.width))
        configuration.height = Int(NativePixelRounding.round(cropNativePx.height))
        configuration.showsCursor = false
        configuration.capturesAudio = false
        configuration.scalesToFit = false
        configuration.preservesAspectRatio = true
        configuration.pixelFormat = kCVPixelFormatType_32BGRA
        configuration.colorSpaceName = CGColorSpace.sRGB
        configuration.queueDepth = 1

        guard outputSize.width > 0, outputSize.height > 0 else {
            throw PipCaptureError.invalidRequest("capture target has no native size")
        }

        let capturedAt = clock()
        let image: CGImage
        do {
            image = try await SCScreenshotManager.captureImage(
                contentFilter: filter,
                configuration: configuration
            )
        } catch {
            throw PipCaptureError.captureFailed("SCScreenshotManager failed: \(error)")
        }

        return PipRawCapture(
            image: image,
            capturedAtMonotonicMs: capturedAt,
            registeredWindowNumbers: excludedWindowNumbers,
            filterExcludedWindowNumbers: resolved.present,
            absentFromShareableContentWindowNumbers: resolved.absent,
            evidenceClass: PipCaptureEvidence.disposableNative
        )
    }

    private func resolveExclusions(
        numbers: [UInt32],
        in content: SCShareableContent
    ) -> (windows: [SCWindow], present: [UInt32], absent: [UInt32]) {
        var byNumber: [UInt32: SCWindow] = [:]
        for window in content.windows {
            byNumber[UInt32(window.windowID)] = window
        }
        var windows: [SCWindow] = []
        var present: [UInt32] = []
        var absent: [UInt32] = []
        for number in numbers.sorted() {
            if let window = byNumber[number] {
                windows.append(window)
                present.append(number)
            } else {
                absent.append(number)
            }
        }
        return (windows, present, absent)
    }
}
#endif
