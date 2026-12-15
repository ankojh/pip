// Pure auto-dodge geometry for the floating L0 bar (M1·1).
//
// The operator plans a click at a target rectangle; before dispatch, native code
// asks this type whether the bar overlaps that rectangle. The rule from PLAN §02 is
// simple and testable: an intersecting target always moves the bar to the opposite
// vertical edge, clamped to the screen's safe area. When a target is larger than
// both edges (for example a full-screen view), the decision is still returned but is
// marked `bestEffort` so the caller can log an honest near-miss instead of claiming
// the bar cleared the target.
//
// This is geometry only. It never posts input and never claims capture exclusion;
// M3·1 owns ScreenCaptureKit pixel proof and M3·2 owns native dispatch.

import CoreGraphics
import Foundation

public enum PipBarEdge: String, Codable, CaseIterable {
    case bottom
    case top

    public var opposite: PipBarEdge {
        self == .bottom ? .top : .bottom
    }
}

public struct PipBarPlacement: Equatable {
    public let edge: PipBarEdge
    public let frame: CGRect

    public init(edge: PipBarEdge, frame: CGRect) {
        self.edge = edge
        self.frame = frame
    }
}

public struct PipBarDodgeDecision: Equatable {
    public let placement: PipBarPlacement
    public let didDodge: Bool
    /// True when the target overlapped both edges even after the flip; the bar is
    /// parked at the clearest legal position and the caller must not claim a clean
    /// dodge in its evidence.
    public let bestEffort: Bool
    public let reason: String

    public init(placement: PipBarPlacement, didDodge: Bool, bestEffort: Bool, reason: String) {
        self.placement = placement
        self.didDodge = didDodge
        self.bestEffort = bestEffort
        self.reason = reason
    }
}

public enum PipBarGeometry {
    /// Compact L0 bar width range from PLAN §02 (360–460 pt).
    public static let defaultBarSize = CGSize(width: 420, height: 48)
    public static let minimumBarWidth: CGFloat = 360
    public static let maximumBarWidth: CGFloat = 460
    /// Gap between the bar and the visible screen edge.
    public static let defaultMargin: CGFloat = 12

    /// Strict positive-area overlap. A shared edge alone does not hide a target.
    public static func intersects(_ lhs: CGRect, _ rhs: CGRect) -> Bool {
        lhs.minX < rhs.maxX
            && rhs.minX < lhs.maxX
            && lhs.minY < rhs.maxY
            && rhs.minY < lhs.maxY
    }

    /// Center a bar of `barSize` on the requested vertical edge inside the display's
    /// visible frame (which already excludes the menu bar and Dock).
    public static func placement(
        edge: PipBarEdge,
        screenVisibleFrame: CGRect,
        barSize: CGSize = PipBarGeometry.defaultBarSize,
        margin: CGFloat = PipBarGeometry.defaultMargin
    ) -> PipBarPlacement {
        let size = clampedBarSize(barSize, in: screenVisibleFrame, margin: margin)
        return contentPlacement(
            edge: edge,
            screenVisibleFrame: screenVisibleFrame,
            contentSize: size,
            margin: margin
        )
    }

    /// Center a deeper surface (L1/L2/L3) without applying the compact L0 width
    /// range. The frame is still clamped to the display's visible area.
    /// `horizontalOffset` preserves a user drag away from center.
    public static func contentPlacement(
        edge: PipBarEdge,
        screenVisibleFrame: CGRect,
        contentSize: CGSize,
        margin: CGFloat = PipBarGeometry.defaultMargin,
        horizontalOffset: CGFloat = 0
    ) -> PipBarPlacement {
        let width = min(max(1, contentSize.width), max(1, screenVisibleFrame.width - margin * 2))
        let height = min(max(1, contentSize.height), max(1, screenVisibleFrame.height - margin * 2))
        let size = CGSize(width: width, height: height)
        let minX = screenVisibleFrame.minX + margin
        let maxX = screenVisibleFrame.maxX - margin - size.width
        let desiredX = screenVisibleFrame.midX - size.width / 2 + horizontalOffset
        let x = min(max(desiredX, minX), max(minX, maxX))
        let y: CGFloat
        switch edge {
        case .bottom:
            y = screenVisibleFrame.minY + margin
        case .top:
            y = screenVisibleFrame.maxY - margin - size.height
        }
        return PipBarPlacement(edge: edge, frame: CGRect(origin: CGPoint(x: x, y: y), size: size))
    }

    /// Return the placement to use before clicking `targetFrame`.
    ///
    /// - If the bar does not overlap the target, the current placement is returned
    ///   unchanged (re-clamped so a display change cannot leave it off-screen).
    /// - If it overlaps, the bar flips to the opposite vertical edge.
    /// - If the target also covers that edge, the bar slides horizontally to the
    ///   side of the target with the most clearance and reports `bestEffort`.
    public static func dodge(
        targetFrame: CGRect,
        currentPlacement: PipBarPlacement,
        screenVisibleFrame: CGRect,
        barSize: CGSize = PipBarGeometry.defaultBarSize,
        margin: CGFloat = PipBarGeometry.defaultMargin
    ) -> PipBarDodgeDecision {
        let clampedCurrent = clamped(currentPlacement, in: screenVisibleFrame, margin: margin)
        guard intersects(targetFrame, clampedCurrent.frame) else {
            let reason = clampedCurrent == currentPlacement
                ? "target does not intersect the L0 bar"
                : "target does not intersect the L0 bar; placement re-clamped to the visible frame"
            return PipBarDodgeDecision(
                placement: clampedCurrent,
                didDodge: false,
                bestEffort: false,
                reason: reason
            )
        }

        let flippedEdge = currentPlacement.edge.opposite
        let flipped = contentPlacement(
            edge: flippedEdge,
            screenVisibleFrame: screenVisibleFrame,
            contentSize: clampedBarSize(barSize, in: screenVisibleFrame, margin: margin),
            margin: margin,
            horizontalOffset: currentPlacement.frame.midX - screenVisibleFrame.midX
        )
        if !intersects(targetFrame, flipped.frame) {
            return PipBarDodgeDecision(
                placement: flipped,
                didDodge: true,
                bestEffort: false,
                reason: "flipped from \(currentPlacement.edge.rawValue) to "
                    + "\(flippedEdge.rawValue) edge to clear the target"
            )
        }

        let size = clampedBarSize(barSize, in: screenVisibleFrame, margin: margin)
        let leftX = targetFrame.minX - margin - size.width
        let rightX = targetFrame.maxX + margin
        let minX = screenVisibleFrame.minX + margin
        let maxX = screenVisibleFrame.maxX - margin - size.width
        let horizontalCandidates = [leftX, rightX]
            .map { min(max($0, minX), max(minX, maxX)) }
            .filter { !intersects(targetFrame, CGRect(x: $0, y: flipped.frame.minY, width: size.width, height: size.height)) }

        if let candidateX = horizontalCandidates.first {
            let frame = CGRect(x: candidateX, y: flipped.frame.minY, width: size.width, height: size.height)
            return PipBarDodgeDecision(
                placement: PipBarPlacement(edge: flippedEdge, frame: frame),
                didDodge: true,
                bestEffort: false,
                reason: "flipped to \(flippedEdge.rawValue) edge and slid clear of the target"
            )
        }

        // Both edges and both sides are covered: keep the flipped edge (it is where
        // the user last saw the bar settle) and report honestly that this is a
        // best-effort position, not a clean dodge.
        let reason = "target covers both vertical edges; bar parked at a best-effort "
            + "\(flippedEdge.rawValue) position without claiming clearance"
        return PipBarDodgeDecision(
            placement: flipped,
            didDodge: true,
            bestEffort: true,
            reason: reason
        )
    }

    private static func clampedBarSize(
        _ barSize: CGSize,
        in visibleFrame: CGRect,
        margin: CGFloat
    ) -> CGSize {
        let width = min(
            max(barSize.width, PipBarGeometry.minimumBarWidth),
            PipBarGeometry.maximumBarWidth
        )
        let availableWidth = max(1, visibleFrame.width - margin * 2)
        return CGSize(width: min(width, availableWidth), height: max(1, barSize.height))
    }

    private static func clamped(
        _ placement: PipBarPlacement,
        in visibleFrame: CGRect,
        margin: CGFloat
    ) -> PipBarPlacement {
        let target = PipBarGeometry.placement(
            edge: placement.edge,
            screenVisibleFrame: visibleFrame,
            barSize: placement.frame.size,
            margin: margin
        )
        guard target.frame != placement.frame else { return placement }
        // Preserve a user-dragged horizontal offset when it stays on-screen; only
        // clamp when the remembered position would leave the visible frame.
        let minX = visibleFrame.minX + margin
        let maxX = visibleFrame.maxX - margin - placement.frame.width
        let x = min(max(placement.frame.minX, minX), max(minX, maxX))
        let frame = CGRect(
            x: x,
            y: target.frame.minY,
            width: placement.frame.width,
            height: placement.frame.height
        )
        return PipBarPlacement(edge: placement.edge, frame: frame)
    }
}

// MARK: - Edge memory

/// Minimal storage seam so edge memory is testable without touching UserDefaults.
public protocol PipKeyValueStore: AnyObject {
    func string(forKey key: String) -> String?
    func set(_ value: String, forKey key: String)
    func remove(forKey key: String)
}

public final class PipUserDefaultsStore: PipKeyValueStore {
    private let defaults: UserDefaults

    public init(defaults: UserDefaults = .standard) {
        self.defaults = defaults
    }

    public func string(forKey key: String) -> String? {
        defaults.string(forKey: key)
    }

    public func set(_ value: String, forKey key: String) {
        defaults.set(value, forKey: key)
    }

    public func remove(forKey key: String) {
        defaults.removeObject(forKey: key)
    }
}

public final class PipInMemoryKeyValueStore: PipKeyValueStore {
    private var values: [String: String]

    public init(values: [String: String] = [:]) {
        self.values = values
    }

    public func string(forKey key: String) -> String? {
        values[key]
    }

    public func set(_ value: String, forKey key: String) {
        values[key] = value
    }

    public func remove(forKey key: String) {
        values.removeValue(forKey: key)
    }
}

/// Persisted L0 anchor: edge plus an optional horizontal offset from center.
/// Default is bottom-center; top-center is a supported preference.
public final class PipBarEdgeMemory {
    public static let edgeKey = "pip.l0.bar.edge"
    public static let horizontalOffsetKey = "pip.l0.bar.horizontalOffset"

    private let store: PipKeyValueStore
    public private(set) var preferredEdge: PipBarEdge
    public private(set) var horizontalOffset: CGFloat

    public init(store: PipKeyValueStore = PipUserDefaultsStore()) {
        self.store = store
        let storedEdge = store.string(forKey: Self.edgeKey).flatMap(PipBarEdge.init(rawValue:))
        self.preferredEdge = storedEdge ?? .bottom
        let storedOffset = store.string(forKey: Self.horizontalOffsetKey)
            .flatMap { Double($0) }
            .map { CGFloat($0) }
        self.horizontalOffset = storedOffset ?? 0
    }

    /// Called after a drag: remember the edge and horizontal displacement.
    public func remember(edge: PipBarEdge, horizontalOffset: CGFloat) {
        preferredEdge = edge
        self.horizontalOffset = horizontalOffset
        store.set(edge.rawValue, forKey: Self.edgeKey)
        store.set(String(Double(horizontalOffset)), forKey: Self.horizontalOffsetKey)
    }

    /// Top-center preference from L1/L3 (no drag required).
    public func setPreferredEdge(_ edge: PipBarEdge) {
        remember(edge: edge, horizontalOffset: horizontalOffset)
    }

    /// Reset returns to the documented default: bottom-center.
    public func reset() {
        store.remove(forKey: Self.edgeKey)
        store.remove(forKey: Self.horizontalOffsetKey)
        preferredEdge = .bottom
        horizontalOffset = 0
    }
}
