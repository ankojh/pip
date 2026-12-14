// Final native pre-dispatch gate (PLAN §03 step 6, §10).
//
// This is the last code executed before any HID event is posted. It rechecks, in
// native code and in this order:
//
//   1. the execution-mode handle is live for this session/generation
//   2. the atomic Stop/Take Over latch has not fired (and generations agree)
//   3. the listen-only takeover tap is healthy and its heartbeat is fresh
//   4. Accessibility and Input Monitoring are currently granted
//   5. the intent/proposal identity and exact target/payload hashes still agree
//   6. the observation is fresh enough for live input
//   7. the ApprovalGrant, if present, still binds every displayed/approved field
//   8. M3·1's stability snapshot matches frontmost window, display, geometry epoch,
//      frame age and local patch tolerance
//   9. the dispatch id has never been consumed
//
// A failure here aborts before any effect. A stale target requests a fresh
// observation; it never retries the old one.

import Foundation
import PipSchema

// MARK: - Decision

public struct PreDispatchDecision: Equatable, Sendable {
    public let passed: Bool
    public let rejection: ActuatorRejection?
    public let detail: String
    public let requiresFreshObservation: Bool

    public var preDispatchCheck: String {
        passed ? "passed" : "failed"
    }

    public static func pass(detail: String) -> PreDispatchDecision {
        PreDispatchDecision(
            passed: true,
            rejection: nil,
            detail: detail,
            requiresFreshObservation: false
        )
    }

    public static func fail(
        _ rejection: ActuatorRejection,
        detail: String? = nil,
        requiresFreshObservation: Bool = false
    ) -> PreDispatchDecision {
        PreDispatchDecision(
            passed: false,
            rejection: rejection,
            detail: detail ?? rejection.detail,
            requiresFreshObservation: requiresFreshObservation
        )
    }
}

// MARK: - Gate

public final class PreDispatchGate {
    public struct Configuration: Equatable, Sendable {
        /// A live action may not use an observation older than this, even though the
        /// wire schema tolerates up to 60 s for recorded evidence.
        public let maxObservationAgeMS: Int
        /// M3·1's local patch capture must be fresher than this.
        public let maxFrameAgeMS: Int
        /// Bounded local patch tolerance in desktop points.
        public let maxTargetPatchShiftPoints: Double

        public init(
            maxObservationAgeMS: Int = 2_000,
            maxFrameAgeMS: Int = 500,
            maxTargetPatchShiftPoints: Double = 2.0
        ) {
            self.maxObservationAgeMS = maxObservationAgeMS
            self.maxFrameAgeMS = maxFrameAgeMS
            self.maxTargetPatchShiftPoints = maxTargetPatchShiftPoints
        }

        public static let `default` = Configuration()
    }

    private let safety: NativeSafetyController
    private let tapHealth: TapHealthProviding
    private let permissions: ActuatorPermissionProviding
    private let modeGuard: ExecutionModeGuard
    private let stability: StabilityCheckProvider
    private let displayedContent: DisplayedApprovalContentProviding
    private let dispatchRegistry: SingleUseDispatchRegistry
    private let clock: () -> Int
    public let configuration: Configuration

    public init(
        safety: NativeSafetyController,
        tapHealth: TapHealthProviding,
        permissions: ActuatorPermissionProviding,
        modeGuard: ExecutionModeGuard,
        stability: StabilityCheckProvider,
        displayedContent: DisplayedApprovalContentProviding,
        dispatchRegistry: SingleUseDispatchRegistry = SingleUseDispatchRegistry(),
        configuration: Configuration = .default,
        clock: @escaping () -> Int = PreDispatchGate.monotonicMS
    ) {
        self.safety = safety
        self.tapHealth = tapHealth
        self.permissions = permissions
        self.modeGuard = modeGuard
        self.stability = stability
        self.displayedContent = displayedContent
        self.dispatchRegistry = dispatchRegistry
        self.configuration = configuration
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    // MARK: Evaluate

    public func evaluate(
        intent: DispatchIntent,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext,
        nowMS: Int? = nil
    ) -> PreDispatchDecision {
        let now = nowMS ?? clock()

        // 1. Capability handle: predict/observe/L4 never obtain one, and a revoked
        //    handle from a previous run is rejected by token identity.
        guard modeGuard.validate(
            handle,
            sessionId: runtime.sessionId,
            generation: runtime.generation
        ) else {
            return .fail(.modeNotAuthorized)
        }

        // 2. Native cutoff latch. A stale generation is equivalent to inhibition:
        //    the run that prepared this intent has been stopped.
        guard !safety.isInhibited else {
            return .fail(.actuatorInhibited)
        }
        guard safety.generation == runtime.generation else {
            return .fail(
                .actuatorInhibited,
                detail: "intent generation \(runtime.generation) is stale; native generation is \(safety.generation)"
            )
        }

        // 3. Tap health. Missing health is never "probably fine".
        let health = tapHealth.tapHealth(nowMS: now)
        guard health.isAutomationAllowed(
            nowMS: now,
            maxAgeMS: TakeoverTapConfiguration.default.maxHeartbeatAgeMS
        ) else {
            return .fail(
                .tapHealthUnavailable,
                detail: "takeover tap status \(health.status.rawValue)"
            )
        }

        // 4. Explicit permissions.
        let permissionSnapshot = permissions.actuatorPermissions(nowMS: now)
        guard permissionSnapshot.canDispatchNativeInput else {
            return .fail(
                .permissionsMissing,
                detail: "Accessibility=\(permissionSnapshot.accessibility.rawValue) "
                    + "InputMonitoring=\(permissionSnapshot.inputMonitoringListen.rawValue)"
            )
        }

        // 5. Intent/proposal identity and native hash recomputation.
        let recomputedTarget: String
        let recomputedPayload: String
        do {
            recomputedTarget = try CanonicalProposalHash.targetHash(intent.proposal.target)
            recomputedPayload = try CanonicalProposalHash.payloadHash(intent.proposal.payload)
        } catch {
            return .fail(.invalidIntent, detail: String(describing: error))
        }
        if let failure = IntentBindingCheck.failure(
            intent: intent,
            runtime: runtime,
            recomputedTargetHash: recomputedTarget,
            recomputedPayloadHash: recomputedPayload
        ) {
            return .fail(failure)
        }
        guard intent.proposal.actionType.actuatorClass == .desktopEffect else {
            return .fail(.noDesktopEffect)
        }

        // 6. Observation freshness.
        guard intent.observationAgeMS <= configuration.maxObservationAgeMS else {
            return .fail(
                .staleObservation,
                detail: "observation age \(intent.observationAgeMS) ms exceeds "
                    + "\(configuration.maxObservationAgeMS) ms",
                requiresFreshObservation: true
            )
        }

        // 7. ApprovalGrant recheck, after the native hash recomputation.
        var grantBound = false
        if let grant = intent.approvalGrant {
            let context = GrantRecheckContext(
                nowMS: now,
                sessionId: runtime.sessionId,
                generation: runtime.generation,
                intent: intent,
                recomputedTargetHash: recomputedTarget,
                recomputedPayloadHash: recomputedPayload,
                displayedFingerprint: displayedContent.displayedFingerprint(
                    forDispatchId: intent.dispatchId
                )
            )
            if let failure = ApprovalGrantRecheck.failure(grant: grant, context: context) {
                let fresh = failure == .approvalMismatch || failure == .expiredApproval
                return .fail(failure, requiresFreshObservation: fresh)
            }
            grantBound = true
        }

        // 8. Live stability snapshot from M3·1's capture/patch provider.
        if let failure = stabilityFailure(intent: intent, runtime: runtime, nowMS: now) {
            return failure
        }

        // 9. Single-use dispatch identity, claimed immediately before the caller
        //    posts. A duplicate is rejected even if its previous attempt was lost.
        switch dispatchRegistry.claim(intent.dispatchId) {
        case .claimed:
            break
        case .duplicate:
            return .fail(.duplicateDispatchId)
        case .capacityExhausted:
            return .fail(.dispatchRegistryFull)
        }

        return .pass(
            detail: grantBound
                ? "grant bound, hashes rechecked, stability stable, tap healthy"
                : "no approval grant bound; hashes rechecked, stability stable, tap healthy"
        )
    }

    // MARK: Focus transitions

    /// Scoped `focus_window` / `raise_app` authorization. It reuses the latch, tap,
    /// permissions and mode checks but does not require a proposal observation; the
    /// caller still supplies a unique native dispatch id and registered expectation.
    public func evaluateFocusTransition(
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext,
        dispatchId: String,
        nowMS: Int? = nil
    ) -> PreDispatchDecision {
        let now = nowMS ?? clock()
        guard modeGuard.validate(
            handle,
            sessionId: runtime.sessionId,
            generation: runtime.generation
        ) else {
            return .fail(.modeNotAuthorized)
        }
        guard !safety.isInhibited else { return .fail(.actuatorInhibited) }
        guard safety.generation == runtime.generation else {
            return .fail(.actuatorInhibited, detail: "focus transition uses a stale generation")
        }
        let health = tapHealth.tapHealth(nowMS: now)
        guard health.isAutomationAllowed(
            nowMS: now,
            maxAgeMS: TakeoverTapConfiguration.default.maxHeartbeatAgeMS
        ) else {
            return .fail(.tapHealthUnavailable, detail: "takeover tap status \(health.status.rawValue)")
        }
        let snapshot = permissions.actuatorPermissions(nowMS: now)
        guard snapshot.canDispatchNativeInput else {
            return .fail(.permissionsMissing)
        }
        switch dispatchRegistry.claim(dispatchId) {
        case .claimed: break
        case .duplicate: return .fail(.duplicateDispatchId)
        case .capacityExhausted: return .fail(.dispatchRegistryFull)
        }
        return .pass(detail: "focus transition authorized by the native gate")
    }

    // MARK: Stability

    private func stabilityFailure(
        intent: DispatchIntent,
        runtime: ActuatorRuntimeContext,
        nowMS: Int
    ) -> PreDispatchDecision? {
        let target = intent.proposal.target
        let displayId = target?.coordinates?.displayId
        let request = StabilityCheckRequest(
            dispatchId: intent.dispatchId,
            observationId: intent.proposal.observationId,
            observationHash: intent.observationHash,
            scopedWindowId: intent.scopedWindowId,
            expectedFrontmostBundleIdentifier: runtime.expectedFrontmostBundleIdentifier,
            expectedActiveDisplayId: displayId,
            geometryEpoch: intent.geometryEpoch,
            targetRegion: Self.localTargetRegion(for: target),
            observationAgeMS: intent.observationAgeMS,
            maxFrameAgeMS: configuration.maxFrameAgeMS,
            maxTargetPatchShiftPoints: configuration.maxTargetPatchShiftPoints
        )
        let result = stability.checkStability(for: request)
        switch result.verdict {
        case .stable:
            break
        case .stale(let reason):
            let rejection: ActuatorRejection
            switch reason {
            case .frontmostAppChanged, .windowChanged, .windowNotVisible, .focusLost:
                rejection = .focusChanged
            case .activeDisplayChanged:
                rejection = .geometryChanged
            case .frameTooOld, .observationTooOld:
                rejection = .staleObservation
            case .geometryEpochChanged:
                rejection = .geometryChanged
            case .targetPatchShifted:
                rejection = .staleTarget
            case .providerUnavailable:
                rejection = .stabilityUnavailable
            }
            return .fail(rejection, detail: "stability stale: \(reason.rawValue)", requiresFreshObservation: true)
        case .unavailable(let reason):
            return .fail(
                .stabilityUnavailable,
                detail: "stability provider unavailable: \(reason)",
                requiresFreshObservation: true
            )
        }

        let snapshot = result.snapshot
        let frameAge = nowMS - snapshot.capturedAtMS
        guard snapshot.capturedAtMS > 0, frameAge >= 0, frameAge <= configuration.maxFrameAgeMS else {
            return .fail(
                .staleObservation,
                detail: "stability frame age \(frameAge) ms exceeds \(configuration.maxFrameAgeMS) ms",
                requiresFreshObservation: true
            )
        }
        guard snapshot.geometryEpoch == intent.geometryEpoch,
              snapshot.geometryEpoch == runtime.geometryEpoch else {
            return .fail(.geometryChanged, requiresFreshObservation: true)
        }
        guard snapshot.scopedWindowVisible, snapshot.scopedWindowIsFrontmost else {
            return .fail(.focusChanged, requiresFreshObservation: true)
        }
        if let expected = runtime.expectedFrontmostBundleIdentifier,
           snapshot.frontmostBundleIdentifier != expected {
            return .fail(.focusChanged, requiresFreshObservation: true)
        }
        if let expectedDisplay = displayId,
           snapshot.activeDisplayId != expectedDisplay {
            return .fail(.geometryChanged, requiresFreshObservation: true)
        }
        if let shift = snapshot.localPatchShiftPoints,
           shift > configuration.maxTargetPatchShiftPoints {
            return .fail(
                .staleTarget,
                detail: "local target patch shifted \(shift) pt",
                requiresFreshObservation: true
            )
        }
        if intent.focusState == .unknown {
            return .fail(.focusChanged, requiresFreshObservation: true)
        }
        if [.typeText, .keyPress, .hotkey].contains(intent.proposal.actionType),
           intent.focusState != .focused {
            return .fail(
                .focusChanged,
                detail: "keyboard actions require a focused field",
                requiresFreshObservation: true
            )
        }
        return nil
    }

    /// Bounded local region for the stability provider. A coordinates target uses a
    /// small patch around the point; a region/element target uses its reviewed bounds.
    static func localTargetRegion(for target: ProposalTarget?) -> Region? {
        guard let target else { return nil }
        if let region = target.region { return region }
        if let bounds = target.elementRef?.bounds { return bounds }
        guard let coordinates = target.coordinates else { return nil }
        let point = coordinates.point
        let halfWidth = 2.0
        let x = max(0, point.x - halfWidth)
        let y = max(0, point.y - halfWidth)
        let width = min(4.0, max(0.5, SchemaV1.maxCoordinate - x))
        let height = min(4.0, max(0.5, SchemaV1.maxCoordinate - y))
        return SchemaGeometry.region(x: x, y: y, width: width, height: height)
    }
}
