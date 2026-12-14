// Native actuator vocabulary shared by the M3·2 dispatch, safety and permission
// layers.
//
// A proposal carries *desire*; this file carries the small, auditable vocabulary
// the native actuator uses while turning an approved intent into at most one
// bounded desktop action. Nothing here can approve itself: the authoritative
// checks live in `PreDispatchGate`, `ApprovalGrantRecheck` and
// `NativeSafetyController`.

import Foundation
import PipSchema

// MARK: - Execution mode

/// Actuator-facing execution modes.
///
/// The UI's `PipExecutionMode` is intentionally not reused here: `observe`,
/// `predict` and L4 side tools must be *provably* unable to obtain an actuator
/// handle, and a narrower enum makes that rule auditable.
public enum ActuatorExecutionMode: String, Codable, CaseIterable, Sendable {
    case observe
    case step
    case boundedAutonomy = "bounded_autonomy"
    case predict
    case l4

    /// Only `step` and `boundedAutonomy` may post native input. Observe reads,
    /// predict reasons, and L4 workbenches manipulate flows off the live desktop.
    public var mayPostNativeInput: Bool {
        switch self {
        case .step, .boundedAutonomy:
            return true
        case .observe, .predict, .l4:
            return false
        }
    }

    public var displayName: String {
        switch self {
        case .observe: return "Observe"
        case .step: return "Step"
        case .boundedAutonomy: return "Bounded autonomy"
        case .predict: return "Predict"
        case .l4: return "L4 side tool"
        }
    }

    /// Maps a shell/engine mode string onto the actuator vocabulary. `auto` is the
    /// product name for bounded autonomy. Unknown values fail closed (nil).
    public init?(modeString: String) {
        switch modeString.lowercased() {
        case "observe": self = .observe
        case "step": self = .step
        case "auto", "autonomy", "bounded_autonomy": self = .boundedAutonomy
        case "predict": self = .predict
        case "l4", "side_tool", "workbench": self = .l4
        default: return nil
        }
    }
}

// MARK: - Desktop geometry

/// A pointer location in global desktop points. Unlike the schema `Point` this
/// permits negative origins, which real multi-display desktops have.
public struct DesktopLocation: Codable, Equatable, Sendable {
    public let x: Double
    public let y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }

    public var isValid: Bool {
        x.isFinite && y.isFinite && abs(x) <= SchemaV1.maxCoordinate && abs(y) <= SchemaV1.maxCoordinate
    }
}

// MARK: - Schema geometry bridge

/// Builds schema `Point` / `Region` values from fields. Schema records are frozen
/// with public read-only properties and no public memberwise initializer, so the
/// native shell round-trips through their public Codable conformance.
public enum SchemaGeometry {
    public static func point(x: Double, y: Double) -> Point? {
        let wire: [String: JSONValue] = ["x": .double(x), "y": .double(y)]
        guard let data = try? JSONEncoder().encode(JSONValue.object(wire)) else { return nil }
        return try? JSONDecoder().decode(Point.self, from: data)
    }

    public static func region(x: Double, y: Double, width: Double, height: Double) -> Region? {
        let wire: [String: JSONValue] = [
            "x": .double(x),
            "y": .double(y),
            "width": .double(width),
            "height": .double(height)
        ]
        guard let data = try? JSONEncoder().encode(JSONValue.object(wire)) else { return nil }
        return try? JSONDecoder().decode(Region.self, from: data)
    }
}

// MARK: - Pip event stamping

/// Coarse origin of a stamped CoreGraphics event.
public enum HIDEventOrigin: String, Codable, CaseIterable, Sendable {
    case actuator
    case ui
}

/// A nonce-bearing user-data tag written onto every Pip-generated `CGEvent`.
///
/// The tag lets the listen-only takeover tap distinguish Pip's own actuator and UI
/// events from physical user input without inspecting key identity. Physical events
/// carry no (or a foreign) tag. The encoding is:
///
///     bits 63…32  magic "PIP\0"
///     bits 31…24  origin code (1 = actuator, 2 = UI)
///     bits 23…0   random nonce
public struct HIDEventStamp: Equatable, Sendable {
    public static let magic: Int64 = 0x5049_5000
    public static let nonceMask: Int64 = 0xFF_FFFF

    public let origin: HIDEventOrigin
    public let nonce: Int64

    public init(origin: HIDEventOrigin, nonce: Int64) {
        self.origin = origin
        self.nonce = nonce & Self.nonceMask
    }

    public static func random(origin: HIDEventOrigin) -> HIDEventStamp {
        HIDEventStamp(origin: origin, nonce: Int64.random(in: 0..<nonceMask))
    }

    public var userData: Int64 {
        (Self.magic << 32) | (originCode << 24) | (nonce & Self.nonceMask)
    }

    private var originCode: Int64 {
        switch origin {
        case .actuator: return 1
        case .ui: return 2
        }
    }

    /// Decodes the origin of a stamped event, or nil when the tag is not ours.
    public static func decode(_ userData: Int64) -> HIDEventOrigin? {
        guard (userData >> 32) == magic else { return nil }
        switch (userData >> 24) & 0xFF {
        case 1: return .actuator
        case 2: return .ui
        default: return nil
        }
    }

    public static func isPipGenerated(_ userData: Int64) -> Bool {
        decode(userData) != nil
    }
}

// MARK: - Rejections

/// Typed native rejection reasons. They are safe to log; none carries input text.
public enum ActuatorRejection: String, Codable, CaseIterable, Equatable, Sendable {
    case modeNotAuthorized = "mode_not_authorized"
    case actuatorInhibited = "actuator_inhibited"
    case tapHealthUnavailable = "tap_health_unavailable"
    case permissionsMissing = "permissions_missing"
    case invalidIntent = "invalid_intent"
    case unsupportedAction = "unsupported_action"
    case noDesktopEffect = "no_desktop_effect"
    case targetUnresolved = "target_unresolved"
    case dragDestinationUnavailable = "drag_destination_unavailable"
    case invalidKeyChord = "invalid_key_chord"
    case secureFieldRefused = "secure_field_refused"
    case payloadTooLarge = "payload_too_large"
    case expiredApproval = "expired_approval"
    case approvalMismatch = "approval_mismatch"
    case displayedFingerprintUnattested = "displayed_fingerprint_unattested"
    case duplicateDispatchId = "duplicate_dispatch_id"
    case dispatchRegistryFull = "dispatch_registry_full"
    case staleObservation = "stale_observation"
    case staleTarget = "stale_target"
    case geometryChanged = "geometry_changed"
    case focusChanged = "focus_changed"
    case stabilityUnavailable = "stability_unavailable"
    case clipboardUnavailable = "clipboard_unavailable"
    case concurrentDispatch = "concurrent_dispatch"
    case internalError = "internal_error"

    public var detail: String {
        switch self {
        case .modeNotAuthorized:
            return "this execution mode does not hold an actuator handle"
        case .actuatorInhibited:
            return "the native Stop/Take Over latch is inhibited; no new task event may be posted"
        case .tapHealthUnavailable:
            return "takeover-tap health is missing or stale; native automation is inhibited"
        case .permissionsMissing:
            return "Accessibility or Input Monitoring permission is not granted"
        case .invalidIntent:
            return "the dispatch intent failed native schema validation"
        case .unsupportedAction:
            return "the requested action is not supported by this native actuator"
        case .noDesktopEffect:
            return "the action has no desktop effect and never reaches the HID actuator"
        case .targetUnresolved:
            return "the proposal target could not be resolved to a desktop point"
        case .dragDestinationUnavailable:
            return "no bounded drag destination is bound to this intent"
        case .invalidKeyChord:
            return "the key chord contains an unknown or unsupported key"
        case .secureFieldRefused:
            return "a secure input field is active; text entry is paused"
        case .payloadTooLarge:
            return "the typed payload exceeds the schema or actuator bound"
        case .expiredApproval:
            return "the approval grant has expired"
        case .approvalMismatch:
            return "the approval grant no longer matches the exact proposal after approval"
        case .displayedFingerprintUnattested:
            return "the grant's displayed-content fingerprint was not minted for this dispatch"
        case .duplicateDispatchId:
            return "this dispatch_id was already consumed; unresolved effects are never replayed"
        case .dispatchRegistryFull:
            return "the single-use dispatch registry is full; refusing new work"
        case .staleObservation:
            return "the observation is too old for a live dispatch; observe again"
        case .staleTarget:
            return "the local target patch moved since the observation; re-observe before acting"
        case .geometryChanged:
            return "display or geometry epoch changed since the observation"
        case .focusChanged:
            return "frontmost window or focus changed since the observation"
        case .stabilityUnavailable:
            return "no stable pre-dispatch snapshot is available; refusing to act blind"
        case .clipboardUnavailable:
            return "the clipboard could not be prepared or restored"
        case .concurrentDispatch:
            return "another dispatch is already in flight; the single-owner actuator refuses overlap"
        case .internalError:
            return "the native actuator failed closed"
        }
    }
}

// MARK: - Privacy-safe audit

/// One privacy-safe actuator audit entry.
///
/// It deliberately contains no payload text, key identity, clipboard content or
/// screen pixels. `detail` is chosen from static strings and counts only.
public struct ActuatorAuditEntry: Codable, Equatable, Sendable {
    public let sequence: Int
    public let dispatchId: String
    public let actionType: String
    public let status: String
    public let preDispatchCheck: String
    public let postedTaskEventCount: Int
    public let suppressedTaskEventCount: Int
    public let cleanupReleaseCount: Int
    public let recordedAtMS: Int
    public let detail: String

    public enum CodingKeys: String, CodingKey, CaseIterable {
        case sequence
        case dispatchId = "dispatch_id"
        case actionType = "action_type"
        case status
        case preDispatchCheck = "pre_dispatch_check"
        case postedTaskEventCount = "posted_task_event_count"
        case suppressedTaskEventCount = "suppressed_task_event_count"
        case cleanupReleaseCount = "cleanup_release_count"
        case recordedAtMS = "recorded_at_ms"
        case detail
    }
}

/// Bounded, in-memory audit trail. It is diagnostic, not a recording surface: it
/// can never grow without limit and it never stores input content.
public final class ActuatorAuditLog {
    public static let defaultCapacity = 1_024

    private let lock = NSLock()
    private let capacity: Int
    private var entries: [ActuatorAuditEntry] = []
    private var nextSequence = 0

    public init(capacity: Int = ActuatorAuditLog.defaultCapacity) {
        self.capacity = max(1, capacity)
    }

    @discardableResult
    public func record(
        dispatchId: String,
        actionType: String,
        status: String,
        preDispatchCheck: String,
        postedTaskEventCount: Int,
        suppressedTaskEventCount: Int,
        cleanupReleaseCount: Int,
        recordedAtMS: Int,
        detail: String
    ) -> ActuatorAuditEntry {
        lock.lock()
        defer { lock.unlock() }
        let entry = ActuatorAuditEntry(
            sequence: nextSequence,
            dispatchId: dispatchId,
            actionType: actionType,
            status: status,
            preDispatchCheck: preDispatchCheck,
            postedTaskEventCount: postedTaskEventCount,
            suppressedTaskEventCount: suppressedTaskEventCount,
            cleanupReleaseCount: cleanupReleaseCount,
            recordedAtMS: recordedAtMS,
            detail: detail
        )
        nextSequence += 1
        entries.append(entry)
        if entries.count > capacity {
            entries.removeFirst(entries.count - capacity)
        }
        return entry
    }

    public var snapshot: [ActuatorAuditEntry] {
        lock.lock()
        defer { lock.unlock() }
        return entries
    }

    /// Stable JSON export for diagnostics. Contains the same privacy-safe fields as
    /// the in-memory entries.
    public func exportJSON() -> String {
        let snapshot = self.snapshot
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        guard let data = try? encoder.encode(snapshot),
              let text = String(data: data, encoding: .utf8) else {
            return "[]"
        }
        return text
    }

    public func reset() {
        lock.lock()
        defer { lock.unlock() }
        entries.removeAll(keepingCapacity: false)
        nextSequence = 0
    }
}

// MARK: - Dispatch identity

/// A single-use dispatch identity registry. Once a `dispatch_id` is claimed it is
/// never released: a lost acknowledgement leaves a native effect unresolved rather
/// than being replayed under a new attempt. Capacity exhaustion fails closed.
public final class SingleUseDispatchRegistry {
    public enum ClaimResult: Equatable, Sendable {
        case claimed
        case duplicate
        case capacityExhausted
    }

    public static let defaultCapacity = 4_096

    private let lock = NSLock()
    private let capacity: Int
    private var consumed: Set<String> = []

    public init(capacity: Int = SingleUseDispatchRegistry.defaultCapacity) {
        self.capacity = max(1, capacity)
    }

    public func claim(_ dispatchId: String) -> ClaimResult {
        lock.lock()
        defer { lock.unlock() }
        if consumed.contains(dispatchId) {
            return .duplicate
        }
        if consumed.count >= capacity {
            return .capacityExhausted
        }
        consumed.insert(dispatchId)
        return .claimed
    }

    public var consumedCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return consumed.count
    }
}

// MARK: - Native runtime context

/// Identity of the live native session that may dispatch. The generation is the
/// cancellation generation: Stop bumps it, so an intent prepared before Stop can
/// never be posted afterwards.
public struct ActuatorRuntimeContext: Equatable, Sendable {
    public let sessionId: String
    public let generation: Int
    public let geometryEpoch: Int
    public let expectedFrontmostBundleIdentifier: String?

    public init(
        sessionId: String,
        generation: Int,
        geometryEpoch: Int,
        expectedFrontmostBundleIdentifier: String? = nil
    ) {
        self.sessionId = sessionId
        self.generation = generation
        self.geometryEpoch = geometryEpoch
        self.expectedFrontmostBundleIdentifier = expectedFrontmostBundleIdentifier
    }
}

// MARK: - Action classification

public enum ActuatorActionClass: Equatable, Sendable {
    case desktopEffect
    case noDesktopEffect
}

public extension ActionType {
    /// `wait`, `finish` and `abort` are operator decisions, not desktop input. They
    /// must never reach the HID layer; the actuator still names them explicitly so
    /// an exhaustive switch proves nothing falls through.
    var actuatorClass: ActuatorActionClass {
        switch self {
        case .click, .doubleClick, .rightClick, .move, .drag, .scroll,
             .typeText, .keyPress, .hotkey:
            return .desktopEffect
        case .wait, .finish, .abort:
            return .noDesktopEffect
        }
    }
}
