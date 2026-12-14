// Pre-dispatch stability seam (M3·1 publishes the capture/patch primitive;
// M3·2 owns the final abort policy).
//
// The provider answers one question: "is the live desktop still the desktop the
// observation described, right now?" It returns a small snapshot plus a patch
// verdict. The gate checks the snapshot fields itself and treats an unavailable
// provider as a hard refusal: missing stability evidence blocks live input.

import Foundation
import PipSchema

public enum PatchComparisonVerdict: Equatable, Sendable {
    case stable
    case stale(StalenessReason)
    case unavailable(String)

    public var isStable: Bool {
        if case .stable = self { return true }
        return false
    }
}

public enum StalenessReason: String, Codable, CaseIterable, Sendable {
    case frontmostAppChanged = "frontmost_app_changed"
    case windowChanged = "window_changed"
    case windowNotVisible = "window_not_visible"
    case activeDisplayChanged = "active_display_changed"
    case focusLost = "focus_lost"
    case frameTooOld = "frame_too_old"
    case geometryEpochChanged = "geometry_epoch_changed"
    case targetPatchShifted = "target_patch_shifted"
    case observationTooOld = "observation_too_old"
    case providerUnavailable = "provider_unavailable"
}

/// The M3·1 capture/focus snapshot. Every field is a fact captured on the native
/// side; the gate compares it to the intent rather than trusting the intent.
public struct StabilitySnapshot: Equatable, Sendable {
    public let capturedAtMS: Int
    public let frontmostBundleIdentifier: String?
    public let frontmostWindowId: String?
    public let activeDisplayId: String?
    public let geometryEpoch: Int
    public let scopedWindowVisible: Bool
    public let scopedWindowIsFrontmost: Bool
    public let localPatchShiftPoints: Double?

    public init(
        capturedAtMS: Int,
        frontmostBundleIdentifier: String?,
        frontmostWindowId: String?,
        activeDisplayId: String?,
        geometryEpoch: Int,
        scopedWindowVisible: Bool,
        scopedWindowIsFrontmost: Bool,
        localPatchShiftPoints: Double?
    ) {
        self.capturedAtMS = capturedAtMS
        self.frontmostBundleIdentifier = frontmostBundleIdentifier
        self.frontmostWindowId = frontmostWindowId
        self.activeDisplayId = activeDisplayId
        self.geometryEpoch = geometryEpoch
        self.scopedWindowVisible = scopedWindowVisible
        self.scopedWindowIsFrontmost = scopedWindowIsFrontmost
        self.localPatchShiftPoints = localPatchShiftPoints
    }
}

public struct StabilityCheckRequest: Equatable {
    public let dispatchId: String
    public let observationId: String
    public let observationHash: String
    public let scopedWindowId: String
    public let expectedFrontmostBundleIdentifier: String?
    public let expectedActiveDisplayId: String?
    public let geometryEpoch: Int
    public let targetRegion: Region?
    public let observationAgeMS: Int
    public let maxFrameAgeMS: Int
    public let maxTargetPatchShiftPoints: Double

    public init(
        dispatchId: String,
        observationId: String,
        observationHash: String,
        scopedWindowId: String,
        expectedFrontmostBundleIdentifier: String?,
        expectedActiveDisplayId: String?,
        geometryEpoch: Int,
        targetRegion: Region?,
        observationAgeMS: Int,
        maxFrameAgeMS: Int,
        maxTargetPatchShiftPoints: Double
    ) {
        self.dispatchId = dispatchId
        self.observationId = observationId
        self.observationHash = observationHash
        self.scopedWindowId = scopedWindowId
        self.expectedFrontmostBundleIdentifier = expectedFrontmostBundleIdentifier
        self.expectedActiveDisplayId = expectedActiveDisplayId
        self.geometryEpoch = geometryEpoch
        self.targetRegion = targetRegion
        self.observationAgeMS = observationAgeMS
        self.maxFrameAgeMS = maxFrameAgeMS
        self.maxTargetPatchShiftPoints = maxTargetPatchShiftPoints
    }
}

public struct StabilityCheckResult: Equatable {
    public let snapshot: StabilitySnapshot
    public let verdict: PatchComparisonVerdict

    public init(snapshot: StabilitySnapshot, verdict: PatchComparisonVerdict) {
        self.snapshot = snapshot
        self.verdict = verdict
    }
}

/// Implemented by M3·1's capture subsystem. It must capture/compare a fresh local
/// patch synchronously and stay bounded; it must never return `stable` without an
/// observed snapshot.
public protocol StabilityCheckProvider: AnyObject {
    func checkStability(for request: StabilityCheckRequest) -> StabilityCheckResult
}

/// Honest default until M3·1's provider is composed. It never claims stability.
public final class UnavailableStabilityCheckProvider: StabilityCheckProvider {
    private let reason: String

    public init(reason: String = "the M3·1 capture/stability provider is not bound") {
        self.reason = reason
    }

    public func checkStability(for request: StabilityCheckRequest) -> StabilityCheckResult {
        StabilityCheckResult(
            snapshot: StabilitySnapshot(
                capturedAtMS: 0,
                frontmostBundleIdentifier: nil,
                frontmostWindowId: nil,
                activeDisplayId: nil,
                geometryEpoch: -1,
                scopedWindowVisible: false,
                scopedWindowIsFrontmost: false,
                localPatchShiftPoints: nil
            ),
            verdict: .unavailable(reason)
        )
    }
}

/// Deterministic provider used by synthetic tests and the native integration
/// harness. It is evidence of contract behaviour, not of a live desktop.
public final class StaticStabilityCheckProvider: StabilityCheckProvider {
    public var result: StabilityCheckResult

    public init(result: StabilityCheckResult) {
        self.result = result
    }

    public convenience init(
        snapshot: StabilitySnapshot,
        verdict: PatchComparisonVerdict = .stable
    ) {
        self.init(result: StabilityCheckResult(snapshot: snapshot, verdict: verdict))
    }

    public func checkStability(for request: StabilityCheckRequest) -> StabilityCheckResult {
        result
    }
}

// MARK: - Coordinate seam

/// Resolves a proposal target into global desktop points.
///
/// `desktop_points` targets pass through. `image_pixels` targets need M3·1's exact
/// model-pixel → desktop transform keyed by observation/display; until that resolver
/// is composed, pixel-space attempts fail closed instead of guessing.
public protocol CoordinateSpaceResolving: AnyObject {
    func desktopPoint(
        displayId: String,
        space: CoordinateSpace,
        point: Point
    ) -> DesktopLocation?
}

public final class DesktopPointCoordinateResolver: CoordinateSpaceResolving {
    public init() {}

    public func desktopPoint(
        displayId: String,
        space: CoordinateSpace,
        point: Point
    ) -> DesktopLocation? {
        switch space {
        case .desktopPoints:
            return DesktopLocation(x: point.x, y: point.y)
        case .imagePixels:
            return nil
        }
    }
}

// MARK: - Drag seam

public struct DragPlan: Equatable, Sendable {
    public let start: DesktopLocation
    public let end: DesktopLocation

    public init(start: DesktopLocation, end: DesktopLocation) {
        self.start = start
        self.end = end
    }
}

/// A bounded drag needs a destination that the frozen Schema v1 target cannot
/// express on its own. The app composes a resolver backed by grounding; until then
/// a drag is refused instead of inventing an endpoint.
public protocol DragPlanResolving: AnyObject {
    func dragPlan(for intent: DispatchIntent, start: DesktopLocation) -> DragPlan?
}

public final class UnavailableDragPlanResolver: DragPlanResolving {
    public init() {}

    public func dragPlan(for intent: DispatchIntent, start: DesktopLocation) -> DragPlan? {
        nil
    }
}

/// Resolves a drag inside an explicit schema `region` target: start at the region
/// center, end at the region's far corner. It is bounded by the approved region and
/// is useful for synthetic tests; it is not a general grounding substitute.
public final class RegionBoundedDragPlanResolver: DragPlanResolving {
    private let resolver: CoordinateSpaceResolving

    public init(resolver: CoordinateSpaceResolving = DesktopPointCoordinateResolver()) {
        self.resolver = resolver
    }

    public func dragPlan(for intent: DispatchIntent, start: DesktopLocation) -> DragPlan? {
        guard let target = intent.proposal.target,
              let region = target.region,
              let endPoint = SchemaGeometry.point(
                x: region.x + region.width,
                y: region.y + region.height
              ),
              let end = resolver.desktopPoint(
                displayId: "region",
                space: .desktopPoints,
                point: endPoint
              ) else {
            return nil
        }
        return DragPlan(start: start, end: end)
    }
}
