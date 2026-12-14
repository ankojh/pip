// Hardware-priority native Stop / Take Over latch (PLAN §10, §03 Operator).
//
// The latch is a single atomic state guarded by `OSAllocatedUnfairLock`. Setting it
// never waits for Python, the IPC socket, the UI main thread, capture, inference or
// tensor transfer. Every task event is admitted through the same lock immediately
// before it is posted; cleanup releases bypass admission because they are the only
// events allowed after a cutoff.
//
// The controller is fail-closed: it starts inhibited and must be explicitly re-armed
// after permissions, tap health and a fresh observation are verified.

import Foundation
import os

// MARK: - Reasons

public enum TakeoverReason: String, Codable, CaseIterable, Sendable {
    case userStop = "user_stop"
    case inAppStop = "in_app_stop"
    case emergencyChord = "emergency_chord"
    case physicalMouse = "physical_mouse"
    case physicalKeyboard = "physical_keyboard"
    case screenLocked = "screen_locked"
    case permissionRevoked = "permission_revoked"
    case unexpectedFocusSteal = "unexpected_focus_steal"
    case tapDisabledByTimeout = "tap_disabled_by_timeout"
    case tapDisabledByUserInput = "tap_disabled_by_user_input"
    case tapWatchdogLoss = "tap_watchdog_loss"
    case apiRequest = "api_request"
    case sessionEnded = "session_ended"
}

// MARK: - Cutoff record

public struct SafetyCutoff: Equatable, Sendable {
    public let reason: TakeoverReason
    public let generation: Int
    public let detectedAtMS: Int
    public let inhibitedAtMS: Int
    public let cleanupPostedAtMS: Int?
    public let cleanupReport: CleanupReleaseReport?

    public var detectionToInhibitMS: Int {
        max(0, inhibitedAtMS - detectedAtMS)
    }

    public var detectionToCleanupReleaseMS: Int? {
        guard let cleanupPostedAtMS else { return nil }
        return max(0, cleanupPostedAtMS - detectedAtMS)
    }

    func withCleanup(_ report: CleanupReleaseReport) -> SafetyCutoff {
        SafetyCutoff(
            reason: reason,
            generation: generation,
            detectedAtMS: detectedAtMS,
            inhibitedAtMS: inhibitedAtMS,
            cleanupPostedAtMS: report.postedAtMS,
            cleanupReport: report
        )
    }
}

// MARK: - Notification

public protocol CutoffNotifying: AnyObject {
    func notifyCutoff(_ cutoff: SafetyCutoff)
}

/// Bounded, non-blocking notifier. UI and Python notification happen after the latch
/// is set and cleanup releases are posted, on a utility queue. A hung consumer can
/// delay the notification but can never delay the cutoff.
public final class AsyncCutoffNotifier: CutoffNotifying {
    private let queue: DispatchQueue
    private let handler: (SafetyCutoff) -> Void

    public init(
        label: String = "pip.safety.cutoff.notify",
        handler: @escaping (SafetyCutoff) -> Void
    ) {
        self.queue = DispatchQueue(label: label, qos: .utility)
        self.handler = handler
    }

    public func notifyCutoff(_ cutoff: SafetyCutoff) {
        let handler = self.handler
        queue.async {
            handler(cutoff)
        }
    }
}

// MARK: - Additional cleanup

/// Extra cleanup that is allowed after a cutoff but is not a held-input release
/// (for example restoring a clipboard Pip changed for a paste). It runs after the
/// held-input report is measured so the §10 release interval stays honest.
public protocol AdditionalCutoffCleanup: AnyObject {
    func performAdditionalCutoffCleanup(atMS: Int)
}

// MARK: - Controller

public final class NativeSafetyController {
    private struct State {
        var generation: Int = 0
        var inhibited: Bool = true
        var reason: TakeoverReason?
        var cutoff: SafetyCutoff?
        var rearmCount: Int = 0
    }

    private let clock: () -> Int
    private let lock = OSAllocatedUnfairLock(uncheckedState: State())
    private let heldInputCleanup: CutoffCleanupPerforming?
    private let additionalCleanup: [AdditionalCutoffCleanup]
    private let notifier: CutoffNotifying?
    public let telemetry: CutoffLatencyTelemetry
    public let healthLog: SafetyHealthLog

    public init(
        heldInputCleanup: CutoffCleanupPerforming?,
        additionalCleanup: [AdditionalCutoffCleanup] = [],
        notifier: CutoffNotifying? = nil,
        telemetry: CutoffLatencyTelemetry = CutoffLatencyTelemetry(),
        healthLog: SafetyHealthLog = SafetyHealthLog(),
        clock: @escaping () -> Int = NativeSafetyController.monotonicMS
    ) {
        self.heldInputCleanup = heldInputCleanup
        self.additionalCleanup = additionalCleanup
        self.notifier = notifier
        self.telemetry = telemetry
        self.healthLog = healthLog
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    // MARK: Reads

    public var isInhibited: Bool {
        lock.withLockUnchecked { $0.inhibited }
    }

    /// Monotonic cancellation generation. It increases on every cutoff and every
    /// re-arm, so a late intent from an older generation is rejected.
    public var generation: Int {
        lock.withLockUnchecked { $0.generation }
    }

    public var reason: TakeoverReason? {
        lock.withLockUnchecked { $0.reason }
    }

    public var latestCutoff: SafetyCutoff? {
        lock.withLockUnchecked { $0.cutoff }
    }

    /// Admission for exactly one task event. Cleanup releases never call this; they
    /// are posted by `ModifierAndButtonTracker` after the latch is set.
    public func admitTaskEvent() -> Bool {
        lock.withLockUnchecked { !$0.inhibited }
    }

    // MARK: Cutoff

    /// Atomically inhibit all further task events. Safe to call from the takeover tap
    /// thread, the UI thread or the IPC thread; only the first call performs cleanup.
    @discardableResult
    public func inhibit(
        reason: TakeoverReason,
        detectedAtMS: Int? = nil,
        cleanupReleases: Bool = true
    ) -> SafetyCutoff {
        let now = clock()
        let detection = min(max(0, detectedAtMS ?? now), now)
        let (cutoff, first) = lock.withLockUnchecked { state -> (SafetyCutoff, Bool) in
            if state.inhibited, let existing = state.cutoff {
                return (existing, false)
            }
            state.generation += 1
            state.inhibited = true
            state.reason = reason
            let created = SafetyCutoff(
                reason: reason,
                generation: state.generation,
                detectedAtMS: detection,
                inhibitedAtMS: now,
                cleanupPostedAtMS: nil,
                cleanupReport: nil
            )
            state.cutoff = created
            return (created, true)
        }

        guard first else { return cutoff }

        telemetry.recordDetectionToInhibit(detectionMS: cutoff.detectedAtMS, inhibitMS: cutoff.inhibitedAtMS)
        healthLog.record(
            .cutoffLatched,
            reason: reason,
            generation: cutoff.generation,
            atMS: cutoff.inhibitedAtMS
        )

        var finalCutoff = cutoff
        if cleanupReleases, let heldInputCleanup {
            let report = heldInputCleanup.releaseAllHeldInput(atMS: clock())
            let postedAt = report.postedAtMS
            finalCutoff = cutoff.withCleanup(report)
            lock.withLockUnchecked { state in
                if state.cutoff?.generation == cutoff.generation {
                    state.cutoff = finalCutoff
                }
            }
            telemetry.recordDetectionToCleanupPosted(
                detectionMS: cutoff.detectedAtMS,
                cleanupPostedMS: postedAt
            )
            healthLog.record(
                .cleanupReleasesPosted,
                reason: reason,
                generation: cutoff.generation,
                count: report.releaseCount,
                atMS: postedAt
            )
            if !report.posterBound {
                healthLog.record(
                    .automationInhibited,
                    reason: reason,
                    generation: cutoff.generation,
                    count: 0,
                    atMS: clock()
                )
            }
        }

        for participant in additionalCleanup {
            participant.performAdditionalCutoffCleanup(atMS: clock())
        }

        // Non-blocking by contract: the latch and cleanup are already complete.
        notifier?.notifyCutoff(finalCutoff)
        return finalCutoff
    }

    public func inhibitPermissionLoss(atMS: Int? = nil) {
        healthLog.record(.permissionLost, reason: .permissionRevoked, atMS: atMS ?? clock())
        inhibit(reason: .permissionRevoked, detectedAtMS: atMS)
    }

    public func inhibitScreenLock(atMS: Int? = nil) {
        healthLog.record(.screenLocked, reason: .screenLocked, atMS: atMS ?? clock())
        inhibit(reason: .screenLocked, detectedAtMS: atMS)
    }

    // MARK: Re-arm

    /// Re-arm only after permissions are currently valid and a fresh observation was
    /// taken. Re-arming increments the generation, which invalidates every intent and
    /// callback prepared for the stopped run.
    @discardableResult
    public func rearm(permissionsValid: Bool, freshObservation: Bool) -> Bool {
        guard permissionsValid && freshObservation else {
            healthLog.record(
                .automationInhibited,
                reason: permissionsValid ? nil : .permissionRevoked,
                atMS: clock()
            )
            return false
        }
        return lock.withLockUnchecked { state in
            if !state.inhibited { return true }
            state.generation += 1
            state.inhibited = false
            state.reason = nil
            state.cutoff = nil
            state.rearmCount += 1
            return true
        }
    }

    /// Used when a run/session ends. The controller stays inhibited until a new run
    /// explicitly re-arms after a fresh observation.
    public func endSession() {
        lock.withLockUnchecked { state in
            state.inhibited = true
            state.reason = .sessionEnded
        }
    }
}
