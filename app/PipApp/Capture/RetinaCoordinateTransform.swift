// Exact multi-display Retina coordinate transforms and geometry epochs (M3·1).
//
// Four coordinate spaces are named explicitly; no caller has to infer a scale:
//
//   modelPx            preprocessed model-input pixels, origin at the crop's top-left
//   nativePx           capture-native pixels of the display or scoped window
//   windowLocalPt      points relative to the scoped window's top-left
//   cgDisplayGlobalPt  CoreGraphics global desktop points (top-left origin, y down)
//
// For a display capture `nativePx` starts at the display's top-left; for a window
// capture it starts at the window's top-left. `globalToNative`/`nativeToGlobal` use
// the capture origin (the window origin when scoped, otherwise the display origin).
//
// Arithmetic is exact in floating point for representable coordinates. The only
// unavoidable error is integer pixel rounding, defined separately and bounded at
// 0.5 native pixels per axis. It is never folded into a relaxed point tolerance.
//
// A monotonic `GeometryEpoch` advances on display topology, backing-scale, window
// move/resize/topology and Space changes. Any epoch change invalidates proposals and
// approvals bound to the old epoch.

import CoreGraphics
import Foundation

// MARK: - Spaces and geometry

public enum RetinaCoordinateSpace: String, Codable, CaseIterable {
    case modelPx = "model_px"
    case nativePx = "native_px"
    case windowLocalPt = "window_local_pt"
    case cgDisplayGlobalPt = "cg_display_global_pt"
}

public enum CaptureGeometryError: Error, Equatable, CustomStringConvertible {
    case invalidDisplayId(String)
    case invalidBackingScale(CGFloat)
    case invalidNativeSize(CGSize)
    case invalidWindowSize(CGSize)
    case invalidModelSize(CGSize)
    case invalidCrop(CGRect)
    case cropOutsideCapture(CGRect, CGRect)
    case windowDisplayMismatch(windowDisplayId: String, displayId: String)
    case missingWindowGeometry

    public var description: String {
        switch self {
        case .invalidDisplayId(let displayId):
            return "display id \(displayId.isEmpty ? "<empty>" : displayId) is invalid"
        case .invalidBackingScale(let scale):
            return "backing scale \(scale) is outside the supported range"
        case .invalidNativeSize(let size):
            return "native size \(size) must be positive"
        case .invalidWindowSize(let size):
            return "window size \(size) must be positive"
        case .invalidModelSize(let size):
            return "model size \(size) must be positive"
        case .invalidCrop(let rect):
            return "crop \(rect) must have positive origin and size"
        case .cropOutsideCapture(let crop, let bounds):
            return "crop \(crop) extends outside the capture bounds \(bounds)"
        case .windowDisplayMismatch(let windowDisplayId, let displayId):
            return "window display \(windowDisplayId) does not match display \(displayId)"
        case .missingWindowGeometry:
            return "this transform has no scoped window geometry"
        }
    }
}

public struct CaptureDisplayGeometry: Equatable {
    public let displayId: String
    /// Pixel dimensions at the display's current native mode.
    public let nativeSizePx: CGSize
    /// Native pixels per point: 1.0 for a non-Retina display, 2.0 for typical Retina.
    public let backingScale: CGFloat
    /// CoreGraphics global desktop origin in points; may be negative.
    public let originGlobalPt: CGPoint
    public let isPrimary: Bool

    public init(
        displayId: String,
        nativeSizePx: CGSize,
        backingScale: CGFloat,
        originGlobalPt: CGPoint,
        isPrimary: Bool
    ) throws {
        guard !displayId.isEmpty else {
            throw CaptureGeometryError.invalidDisplayId(displayId)
        }
        guard nativeSizePx.width > 0, nativeSizePx.height > 0 else {
            throw CaptureGeometryError.invalidNativeSize(nativeSizePx)
        }
        guard backingScale > 0, backingScale <= 8 else {
            throw CaptureGeometryError.invalidBackingScale(backingScale)
        }
        self.displayId = displayId
        self.nativeSizePx = nativeSizePx
        self.backingScale = backingScale
        self.originGlobalPt = originGlobalPt
        self.isPrimary = isPrimary
    }

    public var nativeBoundsPx: CGRect {
        CGRect(origin: .zero, size: nativeSizePx)
    }

    public var globalBoundsPt: CGRect {
        CGRect(
            origin: originGlobalPt,
            size: CGSize(
                width: nativeSizePx.width / backingScale,
                height: nativeSizePx.height / backingScale
            )
        )
    }

    public func nativeToGlobal(_ point: CGPoint) -> CGPoint {
        CGPoint(
            x: originGlobalPt.x + point.x / backingScale,
            y: originGlobalPt.y + point.y / backingScale
        )
    }

    public func globalToNative(_ point: CGPoint) -> CGPoint {
        CGPoint(
            x: (point.x - originGlobalPt.x) * backingScale,
            y: (point.y - originGlobalPt.y) * backingScale
        )
    }

    public func nativeToGlobal(_ rect: CGRect) -> CGRect {
        CGRect(
            x: originGlobalPt.x + rect.minX / backingScale,
            y: originGlobalPt.y + rect.minY / backingScale,
            width: rect.width / backingScale,
            height: rect.height / backingScale
        )
    }

    public func globalToNative(_ rect: CGRect) -> CGRect {
        CGRect(
            x: (rect.minX - originGlobalPt.x) * backingScale,
            y: (rect.minY - originGlobalPt.y) * backingScale,
            width: rect.width * backingScale,
            height: rect.height * backingScale
        )
    }
}

public struct CaptureWindowGeometry: Equatable {
    public let windowId: String
    /// Numeric CGWindowID when the platform provides one; used to match the capture
    /// exclusion registry.
    public let windowNumber: UInt32?
    public let displayId: String
    /// Window frame origin in CoreGraphics global desktop points.
    public let originGlobalPt: CGPoint
    /// Window size in points.
    public let sizePt: CGSize

    public init(
        windowId: String,
        windowNumber: UInt32? = nil,
        displayId: String,
        originGlobalPt: CGPoint,
        sizePt: CGSize
    ) throws {
        guard !windowId.isEmpty else {
            throw CaptureGeometryError.invalidWindowSize(sizePt)
        }
        guard sizePt.width > 0, sizePt.height > 0 else {
            throw CaptureGeometryError.invalidWindowSize(sizePt)
        }
        self.windowId = windowId
        self.windowNumber = windowNumber
        self.displayId = displayId
        self.originGlobalPt = originGlobalPt
        self.sizePt = sizePt
    }

    public func nativeSizePx(backingScale: CGFloat) -> CGSize {
        CGSize(width: sizePt.width * backingScale, height: sizePt.height * backingScale)
    }
}

// MARK: - Native-pixel rounding

public enum NativePixelRounding {
    /// Unavoidable integer rounding is bounded per rounded axis. Any measured target
    /// accuracy is reported separately; this constant never relaxes transform math.
    public static let maximumErrorPx: CGFloat = 0.5

    /// Round half away from zero so `2.5 -> 3`, `-2.5 -> -3`. Python parity fixtures
    /// implement the same rule.
    public static func round(_ value: CGFloat) -> CGFloat {
        value.rounded(.toNearestOrAwayFromZero)
    }

    public static func round(_ point: CGPoint) -> CGPoint {
        CGPoint(x: round(point.x), y: round(point.y))
    }

    public static func error(_ value: CGFloat) -> CGFloat {
        abs(round(value) - value)
    }

    public static func maximumAxisError(_ point: CGPoint) -> CGFloat {
        max(error(point.x), error(point.y))
    }

    public static func isWithinBound(_ point: CGPoint) -> Bool {
        maximumAxisError(point) <= maximumErrorPx
    }
}

// MARK: - Exact transform

public struct RetinaCoordinateTransform: Equatable {
    public let display: CaptureDisplayGeometry
    public let window: CaptureWindowGeometry?
    /// Crop within native pixels of the display (display capture) or of the scoped
    /// window (window capture).
    public let cropNativePx: CGRect
    public let modelSizePx: CGSize
    public let geometryEpoch: GeometryEpoch

    public init(
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry? = nil,
        cropNativePx: CGRect,
        modelSizePx: CGSize,
        geometryEpoch: GeometryEpoch
    ) throws {
        guard cropNativePx.width > 0, cropNativePx.height > 0,
              cropNativePx.minX >= 0, cropNativePx.minY >= 0 else {
            throw CaptureGeometryError.invalidCrop(cropNativePx)
        }
        guard modelSizePx.width > 0, modelSizePx.height > 0 else {
            throw CaptureGeometryError.invalidModelSize(modelSizePx)
        }
        if let window {
            guard window.displayId == display.displayId else {
                throw CaptureGeometryError.windowDisplayMismatch(
                    windowDisplayId: window.displayId,
                    displayId: display.displayId
                )
            }
            let windowNative = CGRect(
                origin: .zero,
                size: window.nativeSizePx(backingScale: display.backingScale)
            )
            guard windowNative.contains(cropNativePx) else {
                throw CaptureGeometryError.cropOutsideCapture(cropNativePx, windowNative)
            }
        } else {
            guard display.nativeBoundsPx.contains(cropNativePx) else {
                throw CaptureGeometryError.cropOutsideCapture(
                    cropNativePx,
                    display.nativeBoundsPx
                )
            }
        }
        self.display = display
        self.window = window
        self.cropNativePx = cropNativePx
        self.modelSizePx = modelSizePx
        self.geometryEpoch = geometryEpoch
    }

    public var backingScale: CGFloat {
        display.backingScale
    }

    /// Global desktop point of the capture image's top-left pixel.
    public var captureOriginGlobalPt: CGPoint {
        let origin = window?.originGlobalPt ?? display.originGlobalPt
        return CGPoint(
            x: origin.x + cropNativePx.minX / backingScale,
            y: origin.y + cropNativePx.minY / backingScale
        )
    }

    /// Full native bounds of the display or scoped window, before cropping.
    public var fullNativeBoundsPx: CGRect {
        if let window {
            return CGRect(
                origin: .zero,
                size: window.nativeSizePx(backingScale: backingScale)
            )
        }
        return display.nativeBoundsPx
    }

    public var captureSizeNativePx: CGSize {
        cropNativePx.size
    }

    public var resizeScaleX: CGFloat {
        modelSizePx.width / cropNativePx.width
    }

    public var resizeScaleY: CGFloat {
        modelSizePx.height / cropNativePx.height
    }

    // Display/window global desktop points <-> native pixels.

    public func globalToNative(_ point: CGPoint) -> CGPoint {
        let origin = window?.originGlobalPt ?? display.originGlobalPt
        return CGPoint(
            x: (point.x - origin.x) * backingScale,
            y: (point.y - origin.y) * backingScale
        )
    }

    public func nativeToGlobal(_ point: CGPoint) -> CGPoint {
        let origin = window?.originGlobalPt ?? display.originGlobalPt
        return CGPoint(
            x: origin.x + point.x / backingScale,
            y: origin.y + point.y / backingScale
        )
    }

    // Scoped-window local points <-> native pixels.

    public func windowLocalToNative(_ point: CGPoint) -> CGPoint? {
        guard window != nil else { return nil }
        return CGPoint(x: point.x * backingScale, y: point.y * backingScale)
    }

    public func nativeToWindowLocal(_ point: CGPoint) -> CGPoint? {
        guard window != nil else { return nil }
        return CGPoint(x: point.x / backingScale, y: point.y / backingScale)
    }

    // Native pixels <-> model pixels (exact crop-resize mapping).

    public func nativeToModel(_ point: CGPoint) -> CGPoint {
        CGPoint(
            x: (point.x - cropNativePx.minX) * resizeScaleX,
            y: (point.y - cropNativePx.minY) * resizeScaleY
        )
    }

    public func modelToNative(_ point: CGPoint) -> CGPoint {
        CGPoint(
            x: cropNativePx.minX + point.x / resizeScaleX,
            y: cropNativePx.minY + point.y / resizeScaleY
        )
    }

    // Convenience compositions.

    public func modelToGlobal(_ point: CGPoint) -> CGPoint {
        nativeToGlobal(modelToNative(point))
    }

    public func globalToModel(_ point: CGPoint) -> CGPoint {
        nativeToModel(globalToNative(point))
    }

    public func windowLocalToModel(_ point: CGPoint) -> CGPoint? {
        guard let native = windowLocalToNative(point) else { return nil }
        return nativeToModel(native)
    }

    public func modelToWindowLocal(_ point: CGPoint) -> CGPoint? {
        guard let native = nativeToWindowLocal(modelToNative(point)) else { return nil }
        return native
    }

    /// Schema v1 `coordinate_transform` record for the cropped capture image.
    ///
    /// `imageOriginNativePx` addresses a point inside the cropped image (normally
    /// zero); it is not the crop origin, which is already folded into
    /// `captureOriginGlobalPt`.
    public func schemaCoordinateRecord(
        imageOriginNativePx: CGPoint = .zero
    ) -> PipCaptureCoordinateRecord {
        PipCaptureCoordinateRecord(
            scaleX: Double(1 / backingScale),
            scaleY: Double(1 / backingScale),
            offsetX: Double(captureOriginGlobalPt.x + imageOriginNativePx.x / backingScale),
            offsetY: Double(captureOriginGlobalPt.y + imageOriginNativePx.y / backingScale)
        )
    }
}

/// Schema v1-compatible `coordinate_transform` record.
///
/// The wire keys match `pip_core.schemas.CoordinateTransform` exactly. A local record
/// is used because `PipSchema` records expose decoding rather than a public
/// memberwise initializer, and this file must remain constructible from PipShell.
public struct PipCaptureCoordinateRecord: Codable, Equatable {
    public let sourceSpace: String
    public let targetSpace: String
    public let scaleX: Double
    public let scaleY: Double
    public let offsetX: Double
    public let offsetY: Double

    public init(scaleX: Double, scaleY: Double, offsetX: Double, offsetY: Double) {
        self.sourceSpace = "image_pixels"
        self.targetSpace = "desktop_points"
        self.scaleX = scaleX
        self.scaleY = scaleY
        self.offsetX = offsetX
        self.offsetY = offsetY
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case sourceSpace = "source_space"
        case targetSpace = "target_space"
        case scaleX = "scale_x"
        case scaleY = "scale_y"
        case offsetX = "offset_x"
        case offsetY = "offset_y"
    }

    public func imageToDesktop(x: Double, y: Double) -> (x: Double, y: Double) {
        (x * scaleX + offsetX, y * scaleY + offsetY)
    }
}

// MARK: - Geometry epochs

public struct GeometryEpoch: Codable, Equatable, Comparable, Hashable {
    public let value: Int

    public init(_ value: Int) {
        precondition(value >= 0, "a geometry epoch cannot be negative")
        self.value = value
    }

    public func advanced() -> GeometryEpoch {
        GeometryEpoch(value + 1)
    }

    public static func < (lhs: GeometryEpoch, rhs: GeometryEpoch) -> Bool {
        lhs.value < rhs.value
    }
}

public enum GeometryChangeReason: String, Codable, CaseIterable {
    case displayTopology = "display_topology"
    case backingScale = "backing_scale"
    case windowTopology = "window_topology"
    case windowMove = "window_move"
    case windowResize = "window_resize"
    case spaceSwitch = "space_switch"
}

public struct CaptureDisplaySignature: Codable, Equatable {
    public let displayId: String
    public let nativeWidthPx: Double
    public let nativeHeightPx: Double
    public let backingScale: Double
    public let originX: Double
    public let originY: Double

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case displayId = "display_id"
        case nativeWidthPx = "native_width_px"
        case nativeHeightPx = "native_height_px"
        case backingScale = "backing_scale"
        case originX = "origin_x"
        case originY = "origin_y"
    }
}

public struct CaptureWindowSignature: Codable, Equatable {
    public let windowId: String
    public let displayId: String
    public let originX: Double
    public let originY: Double
    public let width: Double
    public let height: Double

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case windowId = "window_id"
        case displayId = "display_id"
        case originX = "origin_x"
        case originY = "origin_y"
        case width
        case height
    }
}

/// The geometry inputs that invalidate a proposal when they change.
public struct CaptureGeometrySignature: Codable, Equatable {
    public let activeSpaceId: String
    public let displays: [CaptureDisplaySignature]
    public let windows: [CaptureWindowSignature]

    public init(
        activeSpaceId: String,
        displays: [CaptureDisplaySignature],
        windows: [CaptureWindowSignature]
    ) {
        self.activeSpaceId = activeSpaceId
        self.displays = displays
        self.windows = windows
    }

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case activeSpaceId = "active_space_id"
        case displays
        case windows
    }
}

public enum CaptureGeometryChangeDetector {
    /// Deterministic reason order:
    /// display topology, backing scale, window topology, window move, window resize,
    /// Space switch. The first recorded signature is a baseline and bumps nothing.
    public static func changes(
        from previous: CaptureGeometrySignature?,
        to current: CaptureGeometrySignature
    ) -> [GeometryChangeReason] {
        guard let previous else { return [] }
        var reasons: [GeometryChangeReason] = []

        var oldDisplays: [String: CaptureDisplaySignature] = [:]
        for display in previous.displays { oldDisplays[display.displayId] = display }
        var newDisplays: [String: CaptureDisplaySignature] = [:]
        for display in current.displays { newDisplays[display.displayId] = display }

        var displayTopologyChanged = Set(oldDisplays.keys) != Set(newDisplays.keys)
        if !displayTopologyChanged {
            for (displayId, old) in oldDisplays {
                guard let new = newDisplays[displayId] else {
                    displayTopologyChanged = true
                    break
                }
                if old.nativeWidthPx != new.nativeWidthPx
                    || old.nativeHeightPx != new.nativeHeightPx
                    || old.originX != new.originX
                    || old.originY != new.originY {
                    displayTopologyChanged = true
                    break
                }
            }
        }
        if displayTopologyChanged { reasons.append(.displayTopology) }

        var backingScaleChanged = false
        for (displayId, old) in oldDisplays {
            if let new = newDisplays[displayId], old.backingScale != new.backingScale {
                backingScaleChanged = true
                break
            }
        }
        if backingScaleChanged { reasons.append(.backingScale) }

        var oldWindows: [String: CaptureWindowSignature] = [:]
        for window in previous.windows { oldWindows[window.windowId] = window }
        var newWindows: [String: CaptureWindowSignature] = [:]
        for window in current.windows { newWindows[window.windowId] = window }

        if Set(oldWindows.keys) != Set(newWindows.keys) {
            reasons.append(.windowTopology)
        }

        var windowMoved = false
        var windowResized = false
        for (windowId, old) in oldWindows {
            guard let new = newWindows[windowId] else { continue }
            if old.displayId != new.displayId
                || old.originX != new.originX
                || old.originY != new.originY {
                windowMoved = true
            }
            if old.width != new.width || old.height != new.height {
                windowResized = true
            }
        }
        if windowMoved { reasons.append(.windowMove) }
        if windowResized { reasons.append(.windowResize) }
        if previous.activeSpaceId != current.activeSpaceId {
            reasons.append(.spaceSwitch)
        }
        return reasons
    }
}

public struct GeometryEpochChange: Equatable {
    public let epoch: GeometryEpoch
    public let reasons: [GeometryChangeReason]
    public let changedAtMonotonicMs: Int
    public let activeSpaceId: String
    public let detail: String

    public init(
        epoch: GeometryEpoch,
        reasons: [GeometryChangeReason],
        changedAtMonotonicMs: Int,
        activeSpaceId: String,
        detail: String = ""
    ) {
        self.epoch = epoch
        self.reasons = reasons
        self.changedAtMonotonicMs = changedAtMonotonicMs
        self.activeSpaceId = activeSpaceId
        self.detail = detail
    }
}

/// Monotonic epoch owner. It only ever advances one step per recorded change.
public final class GeometryEpochTracker {
    public static let maximumHistory = 64

    private let lock = NSLock()
    private var epoch: GeometryEpoch
    private var signature: CaptureGeometrySignature?
    private var recordedChanges: [GeometryEpochChange] = []
    private let clock: () -> Int

    public init(
        initial: GeometryEpoch = GeometryEpoch(0),
        clock: @escaping () -> Int = {
            Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
        }
    ) {
        self.epoch = initial
        self.clock = clock
    }

    public var current: GeometryEpoch {
        lock.lock()
        defer { lock.unlock() }
        return epoch
    }

    public var lastSignature: CaptureGeometrySignature? {
        lock.lock()
        defer { lock.unlock() }
        return signature
    }

    public var history: [GeometryEpochChange] {
        lock.lock()
        defer { lock.unlock() }
        return recordedChanges
    }

    /// Record the latest signature. Returns the change when one or more reasons
    /// fired; nil when the signature is unchanged (including the first baseline).
    @discardableResult
    public func record(_ next: CaptureGeometrySignature) -> GeometryEpochChange? {
        lock.lock()
        let previous = signature
        let reasons = CaptureGeometryChangeDetector.changes(from: previous, to: next)
        signature = next
        guard !reasons.isEmpty else {
            lock.unlock()
            return nil
        }
        epoch = epoch.advanced()
        let change = GeometryEpochChange(
            epoch: epoch,
            reasons: reasons,
            changedAtMonotonicMs: clock(),
            activeSpaceId: next.activeSpaceId
        )
        recordedChanges.append(change)
        if recordedChanges.count > Self.maximumHistory {
            recordedChanges.removeFirst(recordedChanges.count - Self.maximumHistory)
        }
        lock.unlock()
        return change
    }

    /// Explicit topology/scale/Space notification from an event source.
    @discardableResult
    public func advance(
        _ reason: GeometryChangeReason,
        activeSpaceId: String = "",
        detail: String = ""
    ) -> GeometryEpoch {
        lock.lock()
        epoch = epoch.advanced()
        let change = GeometryEpochChange(
            epoch: epoch,
            reasons: [reason],
            changedAtMonotonicMs: clock(),
            activeSpaceId: activeSpaceId,
            detail: detail
        )
        recordedChanges.append(change)
        if recordedChanges.count > Self.maximumHistory {
            recordedChanges.removeFirst(recordedChanges.count - Self.maximumHistory)
        }
        let result = epoch
        lock.unlock()
        return result
    }

    public func isCurrent(_ candidate: GeometryEpoch) -> Bool {
        current == candidate
    }

    /// Every proposal and approval must be rejected after any epoch change.
    public func invalidates(proposal: GeometryBoundProposal) -> Bool {
        !isCurrent(proposal.geometryEpoch)
    }

    public func invalidates(approval: GeometryBoundApproval) -> Bool {
        !isCurrent(approval.geometryEpoch)
    }
}

public struct GeometryBoundProposal: Equatable {
    public let proposalId: String
    public let observationHash: String
    public let geometryEpoch: GeometryEpoch

    public init(
        proposalId: String,
        observationHash: String,
        geometryEpoch: GeometryEpoch
    ) {
        self.proposalId = proposalId
        self.observationHash = observationHash
        self.geometryEpoch = geometryEpoch
    }
}

public struct GeometryBoundApproval: Equatable {
    public let approvalId: String
    public let geometryEpoch: GeometryEpoch

    public init(approvalId: String, geometryEpoch: GeometryEpoch) {
        self.approvalId = approvalId
        self.geometryEpoch = geometryEpoch
    }
}
