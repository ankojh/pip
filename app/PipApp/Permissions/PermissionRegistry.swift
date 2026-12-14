// Honest permission advertisement for the native actuator (PLAN §10).
//
// Screen Recording, Accessibility and Input Monitoring are separate grants with
// separate consequences. The registry only *reads* them while refreshing; it never
// automates a grant, never retries a denied prompt and never treats Screen Recording
// as permission to post input or listen to the keyboard.
//
// The capability advertisement the runtime consumes is derived from live status and
// the takeover tap's health. Missing tap health always blocks dispatch.

import Foundation
import PipSchema

// MARK: - Status

public enum PermissionStatus: String, Codable, CaseIterable, Sendable {
    case granted
    case denied
    case notDetermined = "not_determined"
    case restricted
    case unknown

    public var isGranted: Bool { self == .granted }

    public var userActionRequired: Bool {
        switch self {
        case .granted: return false
        case .denied, .notDetermined: return true
        case .restricted, .unknown: return true
        }
    }

    public var honestDescription: String {
        switch self {
        case .granted: return "granted"
        case .denied: return "denied; enable it in System Settings"
        case .notDetermined: return "not requested; Pip asks only when you use this capability"
        case .restricted: return "restricted by policy"
        case .unknown: return "unknown; macOS did not report a definite state"
        }
    }
}

public enum PermissionKind: String, Codable, CaseIterable, Sendable {
    case screenRecording = "screen_recording"
    case accessibility
    case inputMonitoring = "input_monitoring"
}

public struct ActuatorPermissionSnapshot: Codable, Equatable, Sendable {
    public let capturedAtMS: Int
    public let screenRecording: PermissionStatus
    public let accessibility: PermissionStatus
    public let inputMonitoringListen: PermissionStatus
    public let inputMonitoringPost: PermissionStatus

    public init(
        capturedAtMS: Int,
        screenRecording: PermissionStatus,
        accessibility: PermissionStatus,
        inputMonitoringListen: PermissionStatus,
        inputMonitoringPost: PermissionStatus
    ) {
        self.capturedAtMS = capturedAtMS
        self.screenRecording = screenRecording
        self.accessibility = accessibility
        self.inputMonitoringListen = inputMonitoringListen
        self.inputMonitoringPost = inputMonitoringPost
    }

    /// Posting input needs Accessibility. Because native Stop/Take Over depends on
    /// Input Monitoring, live automation also requires the listen grant: a run that
    /// cannot be interrupted must not start.
    public var canDispatchNativeInput: Bool {
        accessibility.isGranted && inputMonitoringListen.isGranted
    }

    public var canObserveTakeoverInput: Bool {
        inputMonitoringListen.isGranted
    }
}

public protocol ActuatorPermissionProviding: AnyObject {
    func actuatorPermissions(nowMS: Int) -> ActuatorPermissionSnapshot
}

// MARK: - Capabilities

public enum ActuatorCapabilityName: String, Codable, CaseIterable, Sendable {
    case screenRecording = "native.capture.screen_recording"
    case pointer = "native.hid.pointer"
    case keyboard = "native.hid.keyboard"
    case drag = "native.hid.drag"
    case scroll = "native.hid.scroll"
    case unicodeText = "native.hid.unicode_text"
    case secureFieldGuard = "native.hid.secure_field_guard"
    case windowFocus = "native.hid.window_focus"
    case takeoverTap = "native.takeover.listen_only"
    case emergencyChord = "native.takeover.emergency_chord"
    case stopCutoff = "native.safety.stop_cutoff"

    public static func action(_ action: ActionType) -> String {
        "native.action.\(action.rawValue)"
    }
}

public struct ActuatorCapability: Codable, Equatable, Sendable {
    public let name: String
    public let supported: Bool
    public let reason: String?

    public init(name: String, supported: Bool, reason: String? = nil) {
        self.name = name
        self.supported = supported
        self.reason = supported ? nil : (reason ?? "unavailable")
    }
}

public struct ActuatorCapabilityAdvertisement: Codable, Equatable, Sendable {
    public let generatedAtMS: Int
    public let permissions: ActuatorPermissionSnapshot
    public let tapHealth: TapHealth?
    public let capabilities: [ActuatorCapability]
    public let blockedReasons: [String]
    public let offlineFallbackAvailable: Bool

    public func supports(_ name: String) -> Bool {
        capabilities.first { $0.name == name }?.supported ?? false
    }

    public func supports(_ name: ActuatorCapabilityName) -> Bool {
        supports(name.rawValue)
    }

    public var canDispatchNativeInput: Bool {
        supports(.pointer) && supports(.keyboard)
    }
}

// MARK: - Registry

public protocol ScreenRecordingStatusProviding: AnyObject {
    func screenRecordingStatus() -> PermissionStatus
}

/// Honest placeholder until M3·1's Screen Recording controller is composed.
public final class UnknownScreenRecordingStatusProvider: ScreenRecordingStatusProviding {
    public init() {}
    public func screenRecordingStatus() -> PermissionStatus { .unknown }
}

public final class PermissionRegistry: ActuatorPermissionProviding {
    private struct State {
        var lastSnapshot: ActuatorPermissionSnapshot?
        var revocations: Int = 0
        var lastRevoked: [PermissionKind] = []
    }

    private let accessibility: AccessibilityPermissionProviding
    private let inputMonitoring: InputMonitoringPermissionProviding
    private let screenRecording: ScreenRecordingStatusProviding
    private let clock: () -> Int
    private let onRevocation: ((ActuatorPermissionSnapshot) -> Void)?
    private let lock = NSLock()
    private var state = State()

    public init(
        accessibility: AccessibilityPermissionProviding = AccessibilityPermissionController(),
        inputMonitoring: InputMonitoringPermissionProviding = InputMonitoringPermissionController(),
        screenRecording: ScreenRecordingStatusProviding = UnknownScreenRecordingStatusProvider(),
        clock: @escaping () -> Int = PermissionRegistry.monotonicMS,
        onRevocation: ((ActuatorPermissionSnapshot) -> Void)? = nil
    ) {
        self.accessibility = accessibility
        self.inputMonitoring = inputMonitoring
        self.screenRecording = screenRecording
        self.clock = clock
        self.onRevocation = onRevocation
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    /// Reads all four statuses without prompting. A granted → not-granted transition
    /// is counted once and reported, so revocation can halt dispatch and be shown.
    @discardableResult
    public func refresh() -> ActuatorPermissionSnapshot {
        let now = clock()
        let snapshot = ActuatorPermissionSnapshot(
            capturedAtMS: now,
            screenRecording: screenRecording.screenRecordingStatus(),
            accessibility: accessibility.accessibilityStatus(),
            inputMonitoringListen: inputMonitoring.listenStatus(),
            inputMonitoringPost: inputMonitoring.postStatus()
        )
        var revoked: [PermissionKind] = []
        lock.lock()
        let previous = state.lastSnapshot
        lock.unlock()
        if let previous {
            if previous.screenRecording.isGranted && !snapshot.screenRecording.isGranted {
                revoked.append(.screenRecording)
            }
            if previous.accessibility.isGranted && !snapshot.accessibility.isGranted {
                revoked.append(.accessibility)
            }
            if previous.inputMonitoringListen.isGranted && !snapshot.inputMonitoringListen.isGranted {
                revoked.append(.inputMonitoring)
            }
        }
        lock.lock()
        state.lastSnapshot = snapshot
        if !revoked.isEmpty {
            state.revocations += revoked.count
            state.lastRevoked = revoked
        }
        lock.unlock()
        if !revoked.isEmpty {
            onRevocation?(snapshot)
        }
        return snapshot
    }

    /// Gate-facing read. It refreshes live rather than trusting a stale cache: a
    /// revoked permission must block the very next dispatch, not the next poll.
    public func actuatorPermissions(nowMS: Int) -> ActuatorPermissionSnapshot {
        refresh()
    }

    public var revocationCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return state.revocations
    }

    public var lastRevokedPermissions: [PermissionKind] {
        lock.lock()
        defer { lock.unlock() }
        return state.lastRevoked
    }

    /// The only prompting entry point, reached from an explicit user action. It
    /// requests exactly one grant and never loops or retries.
    @discardableResult
    public func requestUserInitiated(_ kind: PermissionKind) -> PermissionStatus {
        switch kind {
        case .screenRecording:
            return screenRecording.screenRecordingStatus()
        case .accessibility:
            return accessibility.requestAccessibilityIfUserInitiated()
        case .inputMonitoring:
            return inputMonitoring.requestListenAccessIfUserInitiated()
        }
    }

    /// Advertise exact capabilities to the runtime. A missing/failed takeover tap is
    /// treated as "no automation", not as "unknown, try anyway".
    public func capabilities(nowMS: Int? = nil, tapHealth: TapHealth?) -> ActuatorCapabilityAdvertisement {
        let now = nowMS ?? clock()
        let snapshot = refresh()
        let tapReady = tapHealth?.isAutomationAllowed(
            nowMS: now,
            maxAgeMS: TakeoverTapConfiguration.default.maxHeartbeatAgeMS
        ) ?? false
        let canDispatch = snapshot.canDispatchNativeInput && tapReady

        var blocked: [String] = []
        if !snapshot.accessibility.isGranted {
            blocked.append("Accessibility is \(snapshot.accessibility.honestDescription)")
        }
        if !snapshot.inputMonitoringListen.isGranted {
            blocked.append("Input Monitoring is \(snapshot.inputMonitoringListen.honestDescription)")
        }
        if !tapReady {
            blocked.append("The listen-only takeover tap is not healthy; native automation is inhibited")
        }
        if !snapshot.screenRecording.isGranted {
            blocked.append("Screen Recording is \(snapshot.screenRecording.honestDescription)")
        }

        let tapReason: String
        if let tapHealth {
            tapReason = "takeover tap status is \(tapHealth.status.rawValue)"
        } else {
            tapReason = "takeover tap health has not been reported"
        }
        var capabilities: [ActuatorCapability] = [
            ActuatorCapability(
                name: ActuatorCapabilityName.screenRecording.rawValue,
                supported: snapshot.screenRecording.isGranted,
                reason: "Screen Recording is \(snapshot.screenRecording.honestDescription)"
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.pointer.rawValue,
                supported: canDispatch,
                reason: canDispatch ? nil : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.keyboard.rawValue,
                supported: canDispatch,
                reason: canDispatch ? nil : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.drag.rawValue,
                supported: canDispatch,
                reason: canDispatch ? nil : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.scroll.rawValue,
                supported: canDispatch,
                reason: canDispatch ? nil : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.unicodeText.rawValue,
                supported: canDispatch,
                reason: canDispatch ? nil : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.secureFieldGuard.rawValue,
                supported: canDispatch,
                reason: canDispatch
                    ? "text entry pauses on active secure input and never records key identity"
                    : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.windowFocus.rawValue,
                supported: canDispatch,
                reason: canDispatch ? nil : tapReason
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.takeoverTap.rawValue,
                supported: snapshot.inputMonitoringListen.isGranted,
                reason: "Input Monitoring is \(snapshot.inputMonitoringListen.honestDescription)"
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.emergencyChord.rawValue,
                supported: snapshot.inputMonitoringListen.isGranted && tapReady,
                reason: snapshot.inputMonitoringListen.isGranted ? tapReason : "Input Monitoring is not granted"
            ),
            ActuatorCapability(
                name: ActuatorCapabilityName.stopCutoff.rawValue,
                supported: true,
                reason: "declared 100 ms target is verified only by the macOS hardware fault suite"
            )
        ]
        for action in ActionType.allCases {
            capabilities.append(
                ActuatorCapability(
                    name: ActuatorCapabilityName.action(action),
                    supported: action.actuatorClass == .desktopEffect ? canDispatch : false,
                    reason: action.actuatorClass == .desktopEffect
                        ? (canDispatch ? nil : tapReason)
                        : "no desktop effect; handled by the operator state machine"
                )
            )
        }

        return ActuatorCapabilityAdvertisement(
            generatedAtMS: now,
            permissions: snapshot,
            tapHealth: tapHealth,
            capabilities: capabilities,
            blockedReasons: blocked,
            offlineFallbackAvailable: true
        )
    }
}

// MARK: - Tap recovery authorization

/// Real recovery policy for the takeover tap.
///
/// Re-enabling requires current Input Monitoring *and* a still-valid run scope. A
/// user who revoked Input Monitoring intentionally is never overridden by an
/// automatic re-enable.
public final class LiveTapRecoveryAuthorization: TapRecoveryAuthorization {
    private let inputMonitoring: InputMonitoringPermissionProviding
    private let scopeIsValid: () -> Bool

    public init(
        inputMonitoring: InputMonitoringPermissionProviding = InputMonitoringPermissionController(),
        scopeIsValid: @escaping () -> Bool
    ) {
        self.inputMonitoring = inputMonitoring
        self.scopeIsValid = scopeIsValid
    }

    public func listenAccessGranted() -> Bool {
        inputMonitoring.listenStatus().isGranted
    }

    public func canReenableTap() -> Bool {
        listenAccessGranted() && scopeIsValid()
    }
}

// MARK: - End
