// Pre-dispatch stability snapshot and local-patch comparison primitive (M3·1).
//
// M3·1 owns the capture-side snapshot contract, the bounded patch representation and
// the numeric comparison/tolerance primitive. M3·2 owns the final gate policy: when a
// result is outside tolerance, whether the proposal is discarded, re-observed or
// aborted is an M3·2 decision. This file never posts input and never aborts a run.
//
// The snapshot binds the same evidence M0·1 uses for an observation/dispatch intent:
// observation hash, monotonic capture time, maximum frame age, geometry epoch,
// display, frontmost app/window, focus state and a bounded local patch with its own
// hash and luma mean. Two snapshots from different geometry epochs are never
// comparable for dispatch.

import CoreGraphics
import Foundation
import PipSchema

#if canImport(AppKit)
import AppKit
#endif

public enum CaptureTiming {
    /// Default staleness ceiling handed to M3·2. It is deliberately short: the gate
    /// calls this primitive immediately before dispatch.
    public static let defaultMaxFrameAgeMs = 500
    public static let maximumFrameAgeMs = 60_000
}

public struct CapturePatchRect: Codable, Equatable {
    public let x: Double
    public let y: Double
    public let width: Double
    public let height: Double

    public init(x: Double, y: Double, width: Double, height: Double) {
        self.x = x
        self.y = y
        self.width = width
        self.height = height
    }

    public init(_ rect: CGRect) {
        self.init(
            x: Double(rect.minX),
            y: Double(rect.minY),
            width: Double(rect.width),
            height: Double(rect.height)
        )
    }

    public var cgRect: CGRect {
        CGRect(
            x: CGFloat(x),
            y: CGFloat(y),
            width: CGFloat(width),
            height: CGFloat(height)
        )
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case x, y, width, height
    }
}

public enum PatchPixelBufferError: Error, Equatable, CustomStringConvertible {
    case invalidDimensions(width: Int, height: Int)
    case tooManyPixels(width: Int, height: Int, maximum: Int)
    case byteCountMismatch(expected: Int, actual: Int)

    public var description: String {
        switch self {
        case .invalidDimensions(let width, let height):
            return "patch dimensions \(width)x\(height) must be positive"
        case .tooManyPixels(let width, let height, let maximum):
            return "patch \(width)x\(height) exceeds the \(maximum)-pixel bound"
        case .byteCountMismatch(let expected, let actual):
            return "patch RGBA byte count \(actual) does not match the expected \(expected)"
        }
    }
}

/// Bounded local patch used for pre-dispatch comparison. 256×256 RGBA (256 KiB) is
/// enough to cover a normal target while staying cheap to capture and compare.
public struct PatchPixelBuffer: Codable, Equatable {
    public static let maximumPixels = 256 * 256

    public let width: Int
    public let height: Int
    public let rgba: [UInt8]

    public init(width: Int, height: Int, rgba: [UInt8]) throws {
        guard width > 0, height > 0 else {
            throw PatchPixelBufferError.invalidDimensions(width: width, height: height)
        }
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, pixelCount <= Self.maximumPixels else {
            throw PatchPixelBufferError.tooManyPixels(
                width: width,
                height: height,
                maximum: Self.maximumPixels
            )
        }
        let expected = pixelCount * 4
        guard rgba.count == expected else {
            throw PatchPixelBufferError.byteCountMismatch(
                expected: expected,
                actual: rgba.count
            )
        }
        self.width = width
        self.height = height
        self.rgba = rgba
    }

    public init(raster: PipRGBAImage) throws {
        try self.init(width: raster.width, height: raster.height, rgba: raster.bytes)
    }

    public var pixelCount: Int {
        width * height
    }

    public func pixel(x: Int, y: Int) -> PipRGBAPixel? {
        guard x >= 0, x < width, y >= 0, y < height else { return nil }
        let offset = (y * width + x) * 4
        return PipRGBAPixel(
            red: rgba[offset],
            green: rgba[offset + 1],
            blue: rgba[offset + 2],
            alpha: rgba[offset + 3]
        )
    }

    /// SHA-256 over dimensions and RGBA bytes. Callers never invent an ad-hoc hash.
    public var sha256Hex: String {
        var data = Data("\(width)x\(height):".utf8)
        data.append(contentsOf: rgba)
        return PipDigest.sha256Hex(data)
    }

    /// Rec. 709 luma on the 0...255 scale, averaged over the patch.
    public var lumaMean: Double {
        guard pixelCount > 0 else { return 0 }
        var total = 0.0
        for index in 0..<pixelCount {
            let offset = index * 4
            total += 0.2126 * Double(rgba[offset])
                + 0.7152 * Double(rgba[offset + 1])
                + 0.0722 * Double(rgba[offset + 2])
        }
        return total / Double(pixelCount)
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case width, height, rgba
    }
}

public struct CaptureStabilitySnapshot: Codable, Equatable {
    public let observationHash: String
    public let capturedAtMonotonicMs: Int
    public let maxFrameAgeMs: Int
    public let geometryEpoch: Int
    public let displayId: String
    public let frontmostAppBundleId: String
    public let frontmostWindowId: String
    public let focusState: FocusState
    /// Patch bounds in native pixels of the target display/window.
    public let targetPatchRect: CapturePatchRect
    public let targetPatchHash: String
    public let targetPatchLumaMean: Double
    public let patchPixels: PatchPixelBuffer

    public var targetPatchCGRect: CGRect {
        targetPatchRect.cgRect
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case observationHash = "observation_hash"
        case capturedAtMonotonicMs = "captured_at_monotonic_ms"
        case maxFrameAgeMs = "max_frame_age_ms"
        case geometryEpoch = "geometry_epoch"
        case displayId = "display_id"
        case frontmostAppBundleId = "frontmost_app_bundle_id"
        case frontmostWindowId = "frontmost_window_id"
        case focusState = "focus_state"
        case targetPatchRect = "target_patch_rect"
        case targetPatchHash = "target_patch_hash"
        case targetPatchLumaMean = "target_patch_luma_mean"
        case patchPixels = "patch_pixels"
    }
}

public struct PatchComparisonTolerance: Codable, Equatable {
    public static let primitiveVersion = "m3.1.patch-compare.v1"

    /// Mean absolute RGB difference divided by 255; 0 is identical.
    public let normalizedMADCoeiling: Double
    /// Maximum single RGB channel difference, 0...255.
    public let maxChannelDeltaCeiling: Int
    /// Fraction of patch pixels whose maximum channel delta exceeds
    /// `structuralPixelDeltaThreshold`.
    public let structuralDriftCeiling: Double
    public let structuralPixelDeltaThreshold: Int
    public let maxFrameAgeMs: Int
    public let requireGeometryEpochMatch: Bool

    public static let `default` = PatchComparisonTolerance(
        normalizedMADCoeiling: 0.01,
        maxChannelDeltaCeiling: 8,
        structuralDriftCeiling: 0.002,
        structuralPixelDeltaThreshold: 24,
        maxFrameAgeMs: CaptureTiming.defaultMaxFrameAgeMs,
        requireGeometryEpochMatch: true
    )

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case normalizedMADCoeiling = "normalized_mad_ceiling"
        case maxChannelDeltaCeiling = "max_channel_delta_ceiling"
        case structuralDriftCeiling = "structural_drift_ceiling"
        case structuralPixelDeltaThreshold = "structural_pixel_delta_threshold"
        case maxFrameAgeMs = "max_frame_age_ms"
        case requireGeometryEpochMatch = "require_geometry_epoch_match"
    }
}

public struct PatchComparisonResult: Codable, Equatable {
    public let normalizedMAD: Double
    public let maxChannelDelta: Int
    public let structuralDrift: Double
    public let geometryEpochMatched: Bool
    public let frameAgeMs: Int
    public let withinTolerance: Bool
    /// False when the patch dimensions or patch rects differ. The primitive still
    /// returns conservative deltas so M3·2 can classify the mismatch.
    public let sizeMatched: Bool

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case normalizedMAD = "normalized_mad"
        case maxChannelDelta = "max_channel_delta"
        case structuralDrift = "structural_drift"
        case geometryEpochMatched = "geometry_epoch_matched"
        case frameAgeMs = "frame_age_ms"
        case withinTolerance = "within_tolerance"
        case sizeMatched = "size_matched"
    }
}

public enum PatchComparisonPrimitive {
    /// Compute factual patch deltas and evaluate the published tolerance.
    ///
    /// The returned `withinTolerance` is a tolerance fact, not an abort decision.
    /// M3·2 owns whether an out-of-tolerance result discards/re-observes/aborts.
    public static func compare(
        reference: CaptureStabilitySnapshot,
        candidate: CaptureStabilitySnapshot,
        tolerance: PatchComparisonTolerance = .default,
        nowMonotonicMs: Int
    ) -> PatchComparisonResult {
        let referencePixels = reference.patchPixels
        let candidatePixels = candidate.patchPixels
        let sizeMatched = referencePixels.width == candidatePixels.width
            && referencePixels.height == candidatePixels.height
            && reference.targetPatchRect == candidate.targetPatchRect
        let frameAgeMs = max(0, nowMonotonicMs - candidate.capturedAtMonotonicMs)
        let geometryEpochMatched = reference.geometryEpoch == candidate.geometryEpoch

        let normalizedMAD: Double
        let maximumDelta: Int
        let structuralDrift: Double
        if sizeMatched {
            let pixelCount = max(1, referencePixels.pixelCount)
            var totalDelta = 0
            var maximum = 0
            var changedPixels = 0
            for index in 0..<pixelCount {
                let offset = index * 4
                var pixelMaximum = 0
                for channel in 0..<3 {
                    let delta = abs(
                        Int(referencePixels.rgba[offset + channel])
                            - Int(candidatePixels.rgba[offset + channel])
                    )
                    totalDelta += delta
                    if delta > pixelMaximum { pixelMaximum = delta }
                }
                if pixelMaximum > maximum { maximum = pixelMaximum }
                if pixelMaximum > tolerance.structuralPixelDeltaThreshold {
                    changedPixels += 1
                }
            }
            normalizedMAD = Double(totalDelta) / (Double(pixelCount) * 3.0 * 255.0)
            maximumDelta = maximum
            structuralDrift = Double(changedPixels) / Double(pixelCount)
        } else {
            normalizedMAD = 1.0
            maximumDelta = 255
            structuralDrift = 1.0
        }

        let withinTolerance = sizeMatched
            && frameAgeMs <= tolerance.maxFrameAgeMs
            && (!tolerance.requireGeometryEpochMatch || geometryEpochMatched)
            && normalizedMAD <= tolerance.normalizedMADCoeiling
            && maximumDelta <= tolerance.maxChannelDeltaCeiling
            && structuralDrift <= tolerance.structuralDriftCeiling

        return PatchComparisonResult(
            normalizedMAD: normalizedMAD,
            maxChannelDelta: maximumDelta,
            structuralDrift: structuralDrift,
            geometryEpochMatched: geometryEpochMatched,
            frameAgeMs: frameAgeMs,
            withinTolerance: withinTolerance,
            sizeMatched: sizeMatched
        )
    }
}

// MARK: - Snapshot construction

public struct PipFrontmostWindowObservation: Codable, Equatable {
    public let appBundleId: String
    public let windowId: String
    public let focusState: FocusState

    public init(appBundleId: String, windowId: String, focusState: FocusState) {
        self.appBundleId = appBundleId
        self.windowId = windowId
        self.focusState = focusState
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case appBundleId = "app_bundle_id"
        case windowId = "window_id"
        case focusState = "focus_state"
    }
}

public protocol PipFrontmostWindowProviding {
    func observe() -> PipFrontmostWindowObservation
}

public enum StabilitySnapshotBuilder {
    /// Build the shared M3·2 snapshot from a bounded patch capture. The frame image
    /// must be the patch crop; the patch rect remains recorded in native pixels.
    public static func snapshot(
        from frame: PipCapturedFrame,
        frontmost: PipFrontmostWindowObservation
    ) throws -> CaptureStabilitySnapshot {
        let raster = try PipRGBAImage.from(image: frame.image)
        let buffer = try PatchPixelBuffer(raster: raster)
        return CaptureStabilitySnapshot(
            observationHash: frame.observationHash,
            capturedAtMonotonicMs: frame.capturedAtMonotonicMs,
            maxFrameAgeMs: frame.maxFrameAgeMs,
            geometryEpoch: frame.geometryEpoch.value,
            displayId: frame.display.displayId,
            frontmostAppBundleId: frontmost.appBundleId,
            frontmostWindowId: frontmost.windowId,
            focusState: frontmost.focusState,
            targetPatchRect: CapturePatchRect(frame.cropRectNativePx),
            targetPatchHash: buffer.sha256Hex,
            targetPatchLumaMean: buffer.lumaMean,
            patchPixels: buffer
        )
    }
}

public struct PipStabilityPatchRequest: Equatable {
    public let target: CaptureTarget
    public let geometryEpoch: GeometryEpoch
    public let maxFrameAgeMs: Int
    /// Patch bounds in native pixels of the display or scoped window.
    public let patchNativePx: CGRect
    public let frontmost: PipFrontmostWindowObservation

    public init(
        target: CaptureTarget,
        geometryEpoch: GeometryEpoch,
        maxFrameAgeMs: Int = CaptureTiming.defaultMaxFrameAgeMs,
        patchNativePx: CGRect,
        frontmost: PipFrontmostWindowObservation
    ) {
        self.target = target
        self.geometryEpoch = geometryEpoch
        self.maxFrameAgeMs = maxFrameAgeMs
        self.patchNativePx = patchNativePx
        self.frontmost = frontmost
    }

    /// The patch helper fails closed before capture when the patch is not bounded.
    public func validate() throws {
        guard maxFrameAgeMs > 0, maxFrameAgeMs <= CaptureTiming.maximumFrameAgeMs else {
            throw PipCaptureError.invalidRequest(
                "maxFrameAgeMs must be within 1...\(CaptureTiming.maximumFrameAgeMs)"
            )
        }
        guard patchNativePx.width.isFinite, patchNativePx.height.isFinite,
              patchNativePx.width > 0, patchNativePx.height > 0,
              patchNativePx.minX.isFinite, patchNativePx.minY.isFinite,
              patchNativePx.minX >= 0, patchNativePx.minY >= 0 else {
            throw PipCaptureError.invalidRequest(
                "patchNativePx must be finite, non-negative and positive-sized"
            )
        }
        // The capture path expands the patch outward to whole native pixels, so the
        // bound is checked on the expanded rect that is actually captured.
        let expanded = patchNativePx.integral
        guard expanded.width <= CGFloat(PatchPixelBuffer.maximumPixels),
              expanded.height <= CGFloat(PatchPixelBuffer.maximumPixels) else {
            throw PipCaptureError.invalidRequest(
                "stability patch exceeds the \(PatchPixelBuffer.maximumPixels)-pixel bound"
            )
        }
        let width = Int(expanded.width)
        let height = Int(expanded.height)
        guard width > 0, height > 0,
              width * height <= PatchPixelBuffer.maximumPixels else {
            throw PipCaptureError.invalidRequest(
                "stability patch exceeds the \(PatchPixelBuffer.maximumPixels)-pixel bound"
            )
        }
    }
}

public extension PipCapturePipeline {
    /// Capture only the local target patch and publish the shared stability snapshot.
    /// This is the fast helper M3·2 calls immediately before dispatch.
    func captureStabilitySnapshot(
        _ request: PipStabilityPatchRequest
    ) async throws -> CaptureStabilitySnapshot {
        try request.validate()
        let captureRequest = PipCaptureRequest(
            target: request.target,
            geometryEpoch: request.geometryEpoch,
            maxFrameAgeMs: request.maxFrameAgeMs,
            cropNativePx: request.patchNativePx
        )
        let frame = try await capture(captureRequest)
        return try StabilitySnapshotBuilder.snapshot(
            from: frame,
            frontmost: request.frontmost
        )
    }
}

// MARK: - System frontmost observation

#if canImport(AppKit)
/// Lightweight frontmost app/window probe for the snapshot. It is a heuristic:
/// M3·2 owns authoritative focus verification and the final dispatch gate. It never
/// prompts for Accessibility and never reads window content.
public struct PipFrontmostWindowProbe: PipFrontmostWindowProviding {
    public init() {}

    public func observe() -> PipFrontmostWindowObservation {
        let frontmost = NSWorkspace.shared.frontmostApplication
        let bundleId = frontmost?.bundleIdentifier ?? "unknown"
        let ownProcess = ProcessInfo.processInfo.processIdentifier
        let processId = frontmost?.processIdentifier
        let focusState: FocusState = processId == ownProcess ? .unknown : .focused
        var windowId = "unknown"
        if let processId {
            let windows = CGWindowListCopyWindowInfo(
                CGWindowListOption.optionOnScreenOnly.union(.excludeDesktopElements),
                kCGNullWindowID
            ) as? [[String: Any]] ?? []
            let match = windows.first { info in
                let layer = (info[kCGWindowLayer as String] as? NSNumber)?.intValue ?? 0
                let owner = (info[kCGWindowOwnerPID as String] as? NSNumber)?.int32Value ?? -1
                return layer == 0 && owner == processId
            }
            if let number = (match?[kCGWindowNumber as String] as? NSNumber)?.stringValue {
                windowId = number
            }
        }
        return PipFrontmostWindowObservation(
            appBundleId: bundleId,
            windowId: windowId,
            focusState: focusState
        )
    }
}
#endif
