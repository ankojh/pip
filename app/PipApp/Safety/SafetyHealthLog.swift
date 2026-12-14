// Non-sensitive safety health log.
//
// This is the only place native safety events are described. It records a coarse
// kind, an optional typed reason, a generation/count and a timestamp. It can never
// contain keycodes, characters, clipboard content, window titles, screen text or
// tap streams; the `reason` is always a `TakeoverReason` raw value.

import Foundation

public enum SafetyHealthEventKind: String, Codable, CaseIterable, Sendable {
    case cutoffLatched = "cutoff_latched"
    case cleanupReleasesPosted = "cleanup_releases_posted"
    case rearmed
    case permissionLost = "permission_lost"
    case tapDisabled = "tap_disabled"
    case tapReenabled = "tap_reenabled"
    case tapWatchdogLoss = "tap_watchdog_loss"
    case tapUnavailable = "tap_unavailable"
    case screenLocked = "screen_locked"
    case automationInhibited = "automation_inhibited"
}

public struct SafetyHealthEvent: Codable, Equatable, Sendable {
    public let kind: SafetyHealthEventKind
    public let reason: String?
    public let generation: Int?
    public let count: Int?
    public let recordedAtMS: Int
}

public final class SafetyHealthLog {
    public static let defaultCapacity = 256

    private let lock = NSLock()
    private let capacity: Int
    private var events: [SafetyHealthEvent] = []

    public init(capacity: Int = SafetyHealthLog.defaultCapacity) {
        self.capacity = max(1, capacity)
    }

    public func record(
        _ kind: SafetyHealthEventKind,
        reason: TakeoverReason? = nil,
        generation: Int? = nil,
        count: Int? = nil,
        atMS: Int
    ) {
        lock.lock()
        defer { lock.unlock() }
        events.append(
            SafetyHealthEvent(
                kind: kind,
                reason: reason?.rawValue,
                generation: generation,
                count: count,
                recordedAtMS: atMS
            )
        )
        if events.count > capacity {
            events.removeFirst(events.count - capacity)
        }
    }

    public var snapshot: [SafetyHealthEvent] {
        lock.lock()
        defer { lock.unlock() }
        return events
    }

    /// Stable, human-readable lines for diagnostics. Values are typed enums and
    /// integers only, so this cannot become an input recorder.
    public func exportLines() -> [String] {
        snapshot.map { event in
            var line = "at=\(event.recordedAtMS) kind=\(event.kind.rawValue)"
            if let reason = event.reason { line += " reason=\(reason)" }
            if let generation = event.generation { line += " generation=\(generation)" }
            if let count = event.count { line += " count=\(count)" }
            return line
        }
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        events.removeAll(keepingCapacity: false)
    }
}
