// Single-owner native HID actuator (M3·2).
//
// One dispatch at a time. Every action is planned, hashed, gated and then posted as a
// bounded sequence whose every task event is admitted through the native safety latch
// immediately before it is posted. Stop can win between any two events; the remaining
// events are suppressed and held input is released by the cleanup path.
//
// Acknowledgement semantics:
//   * `posted`   at least one task event was posted (possibly partially before Stop)
//   * `rejected` nothing was posted
//   * `canceled` the cutoff won before the first task event
//
// A lost acknowledgement (sink failure after a partial post) throws
// `postOutcomeUnknown`; the caller then records an unresolved dispatch. It is never
// retried automatically.

import Foundation
import PipSchema
import os

// MARK: - Target resolution

public struct ResolvedTarget: Equatable {
    public let point: DesktopLocation
    public let displayId: String?
    public let region: Region?

    public init(point: DesktopLocation, displayId: String?, region: Region?) {
        self.point = point
        self.displayId = displayId
        self.region = region
    }
}

public protocol ActionTargetResolving: AnyObject {
    func resolve(target: ProposalTarget?) -> ResolvedTarget?
}

public final class ProposalTargetResolver: ActionTargetResolving {
    private let coordinates: CoordinateSpaceResolving

    public init(coordinates: CoordinateSpaceResolving = DesktopPointCoordinateResolver()) {
        self.coordinates = coordinates
    }

    public func resolve(target: ProposalTarget?) -> ResolvedTarget? {
        guard let target else { return nil }
        if let point = target.coordinates {
            guard let location = coordinates.desktopPoint(
                displayId: point.displayId,
                space: point.space,
                point: point.point
            ) else {
                return nil
            }
            return ResolvedTarget(
                point: location,
                displayId: point.displayId,
                region: point.displayBounds
            )
        }
        if let region = target.region {
            return ResolvedTarget(
                point: DesktopLocation(
                    x: region.x + region.width / 2,
                    y: region.y + region.height / 2
                ),
                displayId: nil,
                region: region
            )
        }
        if let element = target.elementRef {
            let bounds = element.bounds
            return ResolvedTarget(
                point: DesktopLocation(
                    x: bounds.x + bounds.width / 2,
                    y: bounds.y + bounds.height / 2
                ),
                displayId: nil,
                region: bounds
            )
        }
        return nil
    }
}

// MARK: - Errors

public enum HIDActuatorError: Error, Equatable, CustomStringConvertible {
    case postOutcomeUnknown(String)
    case acknowledgementConstructionFailed(String)

    public var description: String {
        switch self {
        case .postOutcomeUnknown(let detail):
            return "post outcome unknown; the dispatch must be recorded unresolved and never retried: \(detail)"
        case .acknowledgementConstructionFailed(let detail):
            return "native acknowledgement could not be constructed: \(detail)"
        }
    }
}

// MARK: - Actuator

public final class HIDActuator {
    public struct Configuration: Equatable, Sendable {
        public let maxDragDistancePoints: Double
        public let dragSteps: Int
        public let maxScrollDelta: Double
        /// True posts smooth pixel scrolling; false posts a discrete line scroll.
        public let smoothScroll: Bool
        public let focusExpectationGraceMS: Int

        public init(
            maxDragDistancePoints: Double = 2_000,
            dragSteps: Int = 8,
            maxScrollDelta: Double = 1_000,
            smoothScroll: Bool = true,
            focusExpectationGraceMS: Int = 2_000
        ) {
            self.maxDragDistancePoints = maxDragDistancePoints
            self.dragSteps = max(1, dragSteps)
            self.maxScrollDelta = max(1, maxScrollDelta)
            self.smoothScroll = smoothScroll
            self.focusExpectationGraceMS = max(0, focusExpectationGraceMS)
        }

        public static let `default` = Configuration()
    }

    private final class Progress {
        var posted = 0
        var suppressed = false
        var failed = false
        var cleanupReleases = 0
    }

    private let safety: NativeSafetyController
    private let gate: PreDispatchGate
    private let sink: HIDEventPosting
    private let tracker: ModifierAndButtonTracker
    private let clipboard: ClipboardCoordinator
    private let secureFieldGuard: SecureFieldGuard
    private let targetResolver: ActionTargetResolving
    private let dragResolver: DragPlanResolving
    private let focusExpectation: FocusExpectationRegistering?
    private let auditLog: ActuatorAuditLog
    private let clock: () -> Int
    private let inFlight = OSAllocatedUnfairLock(uncheckedState: false)
    public let configuration: Configuration

    public init(
        safety: NativeSafetyController,
        gate: PreDispatchGate,
        sink: HIDEventPosting,
        tracker: ModifierAndButtonTracker,
        clipboard: ClipboardCoordinator,
        secureFieldGuard: SecureFieldGuard = SecureFieldGuard(),
        targetResolver: ActionTargetResolving = ProposalTargetResolver(),
        dragResolver: DragPlanResolving = UnavailableDragPlanResolver(),
        focusExpectation: FocusExpectationRegistering? = nil,
        auditLog: ActuatorAuditLog = ActuatorAuditLog(),
        configuration: Configuration = .default,
        clock: @escaping () -> Int = HIDActuator.monotonicMS
    ) {
        self.safety = safety
        self.gate = gate
        self.sink = sink
        self.tracker = tracker
        self.clipboard = clipboard
        self.secureFieldGuard = secureFieldGuard
        self.targetResolver = targetResolver
        self.dragResolver = dragResolver
        self.focusExpectation = focusExpectation
        self.auditLog = auditLog
        self.configuration = configuration
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    // MARK: Dispatch

    public func dispatch(
        _ intent: DispatchIntent,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext
    ) throws -> DispatchAck {
        guard claimSingleOwner() else {
            return try rejectedAck(
                dispatchId: intent.dispatchId,
                actionType: intent.proposal.actionType.rawValue,
                rejection: .concurrentDispatch,
                check: "failed"
            )
        }
        defer { releaseSingleOwner() }

        let action = intent.proposal.actionType
        guard action.actuatorClass == .desktopEffect else {
            return try rejectedAck(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                rejection: .noDesktopEffect,
                check: "not_run"
            )
        }

        // Resolve the reviewed target before the final gate, so an unsupported
        // coordinate space or missing drag endpoint refuses without consuming the
        // dispatch id.
        var resolved: ResolvedTarget?
        var dragPlan: DragPlan?
        switch action {
        case .click, .doubleClick, .rightClick, .move, .scroll, .drag:
            guard let target = targetResolver.resolve(target: intent.proposal.target) else {
                return try rejectedAck(
                    dispatchId: intent.dispatchId,
                    actionType: action.rawValue,
                    rejection: .targetUnresolved,
                    check: "failed"
                )
            }
            resolved = target
            if action == .drag {
                guard let plan = dragResolver.dragPlan(for: intent, start: target.point) else {
                    return try rejectedAck(
                        dispatchId: intent.dispatchId,
                        actionType: action.rawValue,
                        rejection: .dragDestinationUnavailable,
                        check: "failed"
                    )
                }
                let distance = hypot(plan.end.x - plan.start.x, plan.end.y - plan.start.y)
                guard distance <= configuration.maxDragDistancePoints else {
                    return try rejectedAck(
                        dispatchId: intent.dispatchId,
                        actionType: action.rawValue,
                        rejection: .dragDestinationUnavailable,
                        check: "failed",
                        detail: "drag distance \(Int(distance)) pt exceeds the bounded "
                            + "\(Int(configuration.maxDragDistancePoints)) pt"
                    )
                }
                dragPlan = plan
            }
        case .typeText, .keyPress, .hotkey, .wait, .finish, .abort:
            break
        }

        // Final native gate: mode, latch, tap health, permissions, hashes, grant,
        // stability and single-use dispatch id.
        let decision = gate.evaluate(intent: intent, handle: handle, runtime: runtime)
        guard decision.passed else {
            return try rejectedAck(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                rejection: decision.rejection ?? .internalError,
                check: decision.preDispatchCheck,
                detail: decision.detail
            )
        }

        let progress = Progress()
        switch action {
        case .click:
            guard let target = resolved else { break }
            click(button: .left, at: target.point, clickCount: 1, progress: progress)
        case .doubleClick:
            guard let target = resolved else { break }
            click(button: .left, at: target.point, clickCount: 2, progress: progress)
        case .rightClick:
            guard let target = resolved else { break }
            click(button: .right, at: target.point, clickCount: 1, progress: progress)
        case .move:
            guard let target = resolved else { break }
            _ = post(.move(target.point), progress: progress)
        case .scroll:
            guard let target = resolved, let payload = intent.proposal.payload else { break }
            let dx = min(max(payload.scrollDx.resolved ?? 0, -configuration.maxScrollDelta), configuration.maxScrollDelta)
            let dy = min(max(payload.scrollDy.resolved ?? 0, -configuration.maxScrollDelta), configuration.maxScrollDelta)
            _ = post(
                .scroll(target.point, deltaX: dx, deltaY: dy, smooth: configuration.smoothScroll),
                progress: progress
            )
        case .drag:
            guard let plan = dragPlan else { break }
            drag(plan, progress: progress)
        case .typeText:
            if let rejection = typeText(intent, progress: progress) {
                return try rejectedAck(
                    dispatchId: intent.dispatchId,
                    actionType: action.rawValue,
                    rejection: rejection,
                    check: "failed"
                )
            }
        case .keyPress, .hotkey:
            guard let payload = intent.proposal.payload,
                  let keys = payload.keys else {
                throw HIDActuatorError.acknowledgementConstructionFailed(
                    "keyboard action has no keys after schema validation"
                )
            }
            do {
                let stroke = try KeyChordDecoder.decode(keys: keys)
                shortcut(stroke, progress: progress)
            } catch {
                return try rejectedAck(
                    dispatchId: intent.dispatchId,
                    actionType: action.rawValue,
                    rejection: .invalidKeyChord,
                    check: "failed",
                    detail: "a key token is unknown or unsupported; no event was posted"
                )
            }
        case .wait, .finish, .abort:
            break
        }

        // Any partial action leaves held input only if the cutoff/failure interrupted
        // it. Cleanup releases are allowed after inhibition, so make the state whole.
        if tracker.hasHeldPipInput {
            let cleanup = tracker.releaseAllHeldInput(atMS: clock())
            progress.cleanupReleases += cleanup.releaseCount
        }

        if progress.failed, progress.posted > 0 {
            let detail = "sink failed after \(progress.posted) posted task event(s); "
                + "outcome is unresolved and is never retried automatically"
            audit(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                status: "unresolved",
                check: decision.preDispatchCheck,
                progress: progress,
                detail: detail
            )
            throw HIDActuatorError.postOutcomeUnknown(detail)
        }
        if progress.failed {
            return try rejectedAck(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                rejection: .internalError,
                check: "failed",
                detail: "the event sink failed before any desktop event was posted",
                progress: progress
            )
        }
        if progress.suppressed, progress.posted == 0 {
            return try canceledAck(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                check: decision.preDispatchCheck,
                detail: "the native Stop/Take Over latch fired before any task event was posted",
                progress: progress
            )
        }
        if progress.suppressed {
            if let report = safety.latestCutoff?.cleanupReport {
                progress.cleanupReleases = max(progress.cleanupReleases, report.releaseCount)
            }
            return try postedAck(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                check: decision.preDispatchCheck,
                detail: "native Stop/Take Over fired after \(progress.posted) task event(s); "
                    + "remaining events were suppressed. Posted effects are audited, not retracted; "
                    + "\(progress.cleanupReleases) cleanup release(s) were posted.",
                progress: progress
            )
        }
        if progress.posted == 0 {
            return try rejectedAck(
                dispatchId: intent.dispatchId,
                actionType: action.rawValue,
                rejection: .internalError,
                check: decision.preDispatchCheck,
                detail: "the action produced no desktop event",
                progress: progress
            )
        }
        return try postedAck(
            dispatchId: intent.dispatchId,
            actionType: action.rawValue,
            check: decision.preDispatchCheck,
            detail: nil,
            progress: progress
        )
    }

    // MARK: Native gestures outside the schema action set

    /// Middle-click is part of the native action surface but has no Schema v1
    /// `ActionType`. It uses the same mode/latch/tap/permission gate and single-use
    /// dispatch identity, and it is audited like any other effect.
    public func middleClick(
        at point: DesktopLocation,
        dispatchId: String,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext
    ) throws -> DispatchAck {
        try nativeGesture(
            actionType: "middle_click",
            dispatchId: dispatchId,
            handle: handle,
            runtime: runtime,
            event: .mouseDown(.middle, point, clickCount: 1)
        )
    }

    /// Scoped app/window focus. The expectation is registered before posting so the
    /// takeover tap can distinguish this expected transition from a focus steal.
    public func focusWindow(
        windowId: String,
        appBundleId: String,
        dispatchId: String,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext
    ) throws -> DispatchAck {
        try nativeGesture(
            actionType: "focus_window",
            dispatchId: dispatchId,
            handle: handle,
            runtime: runtime,
            event: .focusWindow(windowId: windowId, appBundleId: appBundleId),
            expectedFocus: (appBundleId, windowId)
        )
    }

    public func raiseApp(
        appBundleId: String,
        dispatchId: String,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext
    ) throws -> DispatchAck {
        try nativeGesture(
            actionType: "raise_app",
            dispatchId: dispatchId,
            handle: handle,
            runtime: runtime,
            event: .raiseApp(appBundleId: appBundleId),
            expectedFocus: (appBundleId, nil)
        )
    }

    private func nativeGesture(
        actionType: String,
        dispatchId: String,
        handle: ActuatorHandle,
        runtime: ActuatorRuntimeContext,
        event: HIDPostEvent,
        expectedFocus: (String, String?)? = nil
    ) throws -> DispatchAck {
        guard claimSingleOwner() else {
            return try rejectedAck(
                dispatchId: dispatchId,
                actionType: actionType,
                rejection: .concurrentDispatch,
                check: "failed"
            )
        }
        defer { releaseSingleOwner() }

        let decision = gate.evaluateFocusTransition(
            handle: handle,
            runtime: runtime,
            dispatchId: dispatchId
        )
        guard decision.passed else {
            return try rejectedAck(
                dispatchId: dispatchId,
                actionType: actionType,
                rejection: decision.rejection ?? .internalError,
                check: decision.preDispatchCheck,
                detail: decision.detail
            )
        }

        if let expectedFocus {
            focusExpectation?.expectFrontmost(
                bundleIdentifier: expectedFocus.0,
                windowIdentifier: expectedFocus.1,
                untilMS: clock() + configuration.focusExpectationGraceMS
            )
        }

        let progress = Progress()
        switch event {
        case .mouseDown(.middle, let point, _):
            _ = post(.move(point), progress: progress)
            let down = post(.mouseDown(.middle, point, clickCount: 1), progress: progress)
            if !down.suppressed && !down.failed {
                tracker.noteButtonPressed(.middle, at: point)
            }
            let up = post(.mouseUp(.middle, point, clickCount: 1), progress: progress)
            if !up.suppressed && !up.failed {
                tracker.noteButtonReleased(.middle)
            }
        default:
            _ = post(event, progress: progress)
        }
        if tracker.hasHeldPipInput {
            let cleanup = tracker.releaseAllHeldInput(atMS: clock())
            progress.cleanupReleases += cleanup.releaseCount
        }

        if progress.failed || progress.suppressed || progress.posted == 0 {
            focusExpectation?.clearFocusExpectation()
        }
        if progress.suppressed, progress.posted == 0 {
            return try canceledAck(
                dispatchId: dispatchId,
                actionType: actionType,
                check: decision.preDispatchCheck,
                detail: "the cutoff fired before the native gesture was posted",
                progress: progress
            )
        }
        if progress.failed, progress.posted > 0 {
            let detail = "native gesture sink failed after partial post "
                + "(posted=\(progress.posted)); outcome is unresolved and is never retried automatically"
            audit(
                dispatchId: dispatchId,
                actionType: actionType,
                status: "unresolved",
                check: decision.preDispatchCheck,
                progress: progress,
                detail: detail
            )
            throw HIDActuatorError.postOutcomeUnknown(detail)
        }
        if progress.failed {
            return try rejectedAck(
                dispatchId: dispatchId,
                actionType: actionType,
                rejection: .internalError,
                check: "failed",
                detail: "the native gesture sink failed"
            )
        }
        return try postedAck(
            dispatchId: dispatchId,
            actionType: actionType,
            check: decision.preDispatchCheck,
            detail: progress.suppressed ? "native gesture posted before the cutoff" : nil,
            progress: progress
        )
    }

    // MARK: Action bodies

    private func click(
        button: HeldMouseButton,
        at point: DesktopLocation,
        clickCount: Int,
        progress: Progress
    ) {
        _ = post(.move(point), progress: progress)
        for count in 1...max(1, clickCount) {
            if progress.suppressed || progress.failed { return }
            let down = post(.mouseDown(button, point, clickCount: count), progress: progress)
            if down.suppressed || down.failed { return }
            tracker.noteButtonPressed(button, at: point)
            let up = post(.mouseUp(button, point, clickCount: count), progress: progress)
            if !up.suppressed && !up.failed {
                tracker.noteButtonReleased(button)
            }
            if up.suppressed || up.failed { return }
        }
    }

    private func drag(_ plan: DragPlan, progress: Progress) {
        _ = post(.move(plan.start), progress: progress)
        if progress.suppressed || progress.failed { return }
        let down = post(.mouseDown(.left, plan.start, clickCount: 1), progress: progress)
        if down.suppressed || down.failed { return }
        tracker.noteButtonPressed(.left, at: plan.start)

        let steps = max(1, configuration.dragSteps)
        for step in 1...steps {
            if progress.suppressed || progress.failed { return }
            let fraction = Double(step) / Double(steps)
            let point = DesktopLocation(
                x: plan.start.x + (plan.end.x - plan.start.x) * fraction,
                y: plan.start.y + (plan.end.y - plan.start.y) * fraction
            )
            let move = post(.move(point), progress: progress)
            if move.suppressed || move.failed { return }
        }
        if progress.suppressed || progress.failed { return }
        let up = post(.mouseUp(.left, plan.end, clickCount: 1), progress: progress)
        if !up.suppressed && !up.failed {
            tracker.noteButtonReleased(.left)
        }
    }

    private func typeText(
        _ intent: DispatchIntent,
        progress: Progress
    ) -> ActuatorRejection? {
        guard let payload = intent.proposal.payload,
              let text = payload.text.resolved,
              TextInjectionPolicy.isWithinBounds(text) else {
            return .invalidIntent
        }
        let decision = secureFieldGuard.evaluate()
        guard decision.allowed else {
            return .secureFieldRefused
        }

        if TextInjectionPolicy.shouldPaste(text) {
            guard clipboard.beginPaste(text: text) else {
                return .clipboardUnavailable
            }
            let result = post(.pasteShortcut, progress: progress)
            if result.postedEventCount > 0 {
                clipboard.completeAfterPaste()
            } else {
                // The cutoff or sink failure won before the shortcut: never leave the
                // approved text sitting on the clipboard.
                clipboard.cancelAndRestoreNow()
            }
            return nil
        }
        _ = post(.unicodeText(text), progress: progress)
        return nil
    }

    private func shortcut(_ stroke: KeyboardStroke, progress: Progress) {
        let order: [HeldModifier] = [.command, .control, .option, .shift, .function]
        var active: Set<HeldModifier> = []
        for modifier in order where stroke.modifiers.contains(modifier) {
            let result = post(.modifierDown(modifier, otherModifiers: active), progress: progress)
            if result.suppressed || result.failed { return }
            tracker.noteModifierPressed(modifier)
            active.insert(modifier)
        }
        let down = post(.keyDown(stroke.keyCode, active), progress: progress)
        if down.suppressed || down.failed { return }
        _ = post(.keyUp(stroke.keyCode, active), progress: progress)
        for modifier in order.reversed() where active.contains(modifier) {
            let up = post(
                .modifierUp(modifier, otherModifiers: active.subtracting([modifier])),
                progress: progress
            )
            if !up.suppressed && !up.failed {
                tracker.noteModifierReleased(modifier)
            }
        }
    }

    // MARK: Posting

    private func post(_ event: HIDPostEvent, progress: Progress) -> HIDPostResult {
        let latch = safety
        let result = sink.post(event) {
            latch.admitTaskEvent()
        }
        progress.posted += result.postedEventCount
        progress.suppressed = progress.suppressed || result.suppressed
        progress.failed = progress.failed || result.failed
        return result
    }

    // MARK: Single owner

    private func claimSingleOwner() -> Bool {
        inFlight.withLockUnchecked { running in
            guard !running else { return false }
            running = true
            return true
        }
    }

    private func releaseSingleOwner() {
        inFlight.withLockUnchecked { $0 = false }
    }

    // MARK: Acks

    private func postedAck(
        dispatchId: String,
        actionType: String,
        check: String,
        detail: String?,
        progress: Progress
    ) throws -> DispatchAck {
        let ack = try makeAck(
            dispatchId: dispatchId,
            status: .posted,
            detail: detail,
            check: check
        )
        audit(
            dispatchId: dispatchId,
            actionType: actionType,
            status: ack.status.rawValue,
            check: check,
            progress: progress,
            detail: detail ?? "posted"
        )
        return ack
    }

    private func rejectedAck(
        dispatchId: String,
        actionType: String,
        rejection: ActuatorRejection,
        check: String,
        detail: String? = nil,
        progress: Progress? = nil
    ) throws -> DispatchAck {
        let text = detail.map { "\(rejection.detail) (\($0))" } ?? rejection.detail
        let ack = try makeAck(
            dispatchId: dispatchId,
            status: .rejected,
            detail: text,
            check: check
        )
        audit(
            dispatchId: dispatchId,
            actionType: actionType,
            status: ack.status.rawValue,
            check: check,
            progress: progress ?? Progress(),
            detail: text
        )
        return ack
    }

    private func canceledAck(
        dispatchId: String,
        actionType: String,
        check: String,
        detail: String,
        progress: Progress
    ) throws -> DispatchAck {
        let ack = try makeAck(
            dispatchId: dispatchId,
            status: .canceled,
            detail: detail,
            check: check
        )
        audit(
            dispatchId: dispatchId,
            actionType: actionType,
            status: ack.status.rawValue,
            check: check,
            progress: progress,
            detail: detail
        )
        return ack
    }

    private func makeAck(
        dispatchId: String,
        status: DispatchStatus,
        detail: String?,
        check: String
    ) throws -> DispatchAck {
        let detailValue: JSONValue
        if let detail {
            detailValue = .string(detail)
        } else {
            detailValue = .object([
                "absent_reason": .string(AbsentReason.notApplicable.rawValue),
                "field_hint": .null,
                "type_hint": .null
            ])
        }
        let wire: [String: JSONValue] = [
            "dispatch_id": .string(dispatchId),
            "posted_at_ms": .int(clock()),
            "status": .string(status.rawValue),
            "detail": detailValue,
            "pre_dispatch_check": .string(check)
        ]
        do {
            let data = try JSONEncoder().encode(wire)
            let ack = try JSONDecoder().decode(DispatchAck.self, from: data)
            try ack.validate()
            return ack
        } catch {
            throw HIDActuatorError.acknowledgementConstructionFailed(String(describing: error))
        }
    }

    private func audit(
        dispatchId: String,
        actionType: String,
        status: String,
        check: String,
        progress: Progress,
        detail: String
    ) {
        auditLog.record(
            dispatchId: dispatchId,
            actionType: actionType,
            status: status,
            preDispatchCheck: check,
            postedTaskEventCount: progress.posted,
            suppressedTaskEventCount: progress.suppressed ? 1 : 0,
            cleanupReleaseCount: progress.cleanupReleases,
            recordedAtMS: clock(),
            detail: detail
        )
    }
}
