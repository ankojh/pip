// Explicit Screen Recording permission handling for M3·1.
//
// Rules this type enforces:
//
// * Pip asks for Screen Recording only when a user starts a live capture, and only
//   while the status is `notDetermined`. A denied or revoked permission is never
//   prompted again; the person is shown recovery guidance instead.
// * The controller never requests Accessibility (AX). AX is a separate, optional
//   channel owned by another milestone; capturing pixels must not trigger an AX
//   prompt as a side effect.
// * A revocation detected during an active run moves the status to
//   `revokedMidRun`, clears the live scope, invokes the halt callback exactly once,
//   and returns control to the caller without crashing.
// * Denied, revoked and unavailable states leave synthetic worlds and offline side
//   tools fully usable. The live-capture capability is simply marked unavailable.

import CoreGraphics
import Foundation

public enum ScreenRecordingStatus: String, Codable, CaseIterable {
    case notDetermined = "not_determined"
    case authorized
    case denied
    case revokedMidRun = "revoked_mid_run"
    case unavailable

    public var canCaptureLivePixels: Bool {
        self == .authorized
    }
}

public enum ScreenRecordingCaptureScope: String, Codable, CaseIterable {
    case none
    case activeDisplay = "active_display"
    case chosenDisplay = "chosen_display"
    case scopedWindow = "scoped_window"
}

public struct ScreenRecordingScopeIndicator: Equatable {
    public let status: ScreenRecordingStatus
    public let captureScope: ScreenRecordingCaptureScope
    public let displayId: String?
    public let windowId: String?
    public let isLive: Bool

    public init(
        status: ScreenRecordingStatus,
        captureScope: ScreenRecordingCaptureScope,
        displayId: String?,
        windowId: String?,
        isLive: Bool
    ) {
        self.status = status
        self.captureScope = captureScope
        self.displayId = displayId
        self.windowId = windowId
        self.isLive = isLive
    }

    /// Short, non-alarming text suitable for the L0 status chip / L2 detail.
    public var summary: String {
        guard isLive else {
            switch status {
            case .authorized:
                return "Screen Recording authorized; capture is idle"
            case .notDetermined:
                return "Screen Recording not requested yet"
            case .denied:
                return "Screen Recording denied; live capture unavailable"
            case .revokedMidRun:
                return "Screen Recording revoked; capture stopped"
            case .unavailable:
                return "Screen capture unavailable on this host"
            }
        }
        switch captureScope {
        case .none:
            return "Screen Recording authorized; capture is idle"
        case .activeDisplay:
            return "Capturing the active display"
        case .chosenDisplay:
            return "Capturing display \(displayId ?? "unknown")"
        case .scopedWindow:
            return "Capturing window \(windowId ?? "unknown")"
        }
    }
}

public struct ScreenRecordingRecoveryGuidance: Equatable {
    public let status: ScreenRecordingStatus
    public let headline: String
    public let steps: [String]
    public let settingsURLString: String
    public let canPromptAgain: Bool

    public var settingsURL: URL? {
        URL(string: settingsURLString)
    }
}

public struct ScreenRecordingFallback: Equatable {
    public let liveCaptureAvailable: Bool
    public let syntheticWorldsAvailable: Bool
    public let offlineSideToolsAvailable: Bool
    public let explanation: String
}

public struct ScreenRecordingHalt: Equatable {
    public let reason: ScreenRecordingStatus
    public let occurredAtMonotonicMs: Int
    public let detail: String
    public let guidance: ScreenRecordingRecoveryGuidance
}

// MARK: - Probe seam

/// Injectable system seam. Unit tests use a fake; the app uses
/// `SystemScreenRecordingProbe`. Requesting access is a separate call so an implicit
/// refresh can never prompt.
public protocol ScreenRecordingPermissionProbing {
    func preflight() -> Bool
    func requestAccess() -> Bool
    func isCapturePlatformAvailable() -> Bool
}

public struct SystemScreenRecordingProbe: ScreenRecordingPermissionProbing {
    public init() {}

    public func preflight() -> Bool {
        #if canImport(CoreGraphics)
        return CGPreflightScreenCaptureAccess()
        #else
        return false
        #endif
    }

    public func requestAccess() -> Bool {
        #if canImport(CoreGraphics)
        return CGRequestScreenCaptureAccess()
        #else
        return false
        #endif
    }

    public func isCapturePlatformAvailable() -> Bool {
        #if os(macOS)
        return true
        #else
        return false
        #endif
    }
}

// MARK: - Controller

public final class ScreenRecordingPermissionController {
    public static let settingsURLString =
        "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
    public static let revocationDetail =
        "screen recording access was revoked while a capture run was active"

    private let probe: ScreenRecordingPermissionProbing
    private let clock: () -> Int
    private let onCaptureHalted: ((ScreenRecordingHalt) -> Void)?
    private let lock = NSLock()

    private var currentStatus: ScreenRecordingStatus
    private var requestedAuthorization = false
    private var runActive = false
    private var captureScope: ScreenRecordingCaptureScope = .none
    private var scopedDisplayId: String?
    private var scopedWindowId: String?

    public init(
        probe: ScreenRecordingPermissionProbing = SystemScreenRecordingProbe(),
        clock: @escaping () -> Int = {
            Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
        },
        onCaptureHalted: ((ScreenRecordingHalt) -> Void)? = nil
    ) {
        self.probe = probe
        self.clock = clock
        self.onCaptureHalted = onCaptureHalted
        // `CGPreflightScreenCaptureAccess` cannot distinguish notDetermined from
        // denied. The first explicit user-initiated request resolves that ambiguity;
        // refresh() never prompts.
        if !probe.isCapturePlatformAvailable() {
            currentStatus = .unavailable
        } else if probe.preflight() {
            currentStatus = .authorized
        } else {
            currentStatus = .notDetermined
        }
    }

    public var status: ScreenRecordingStatus {
        lock.lock()
        defer { lock.unlock() }
        return currentStatus
    }

    public var isAuthorized: Bool {
        status == .authorized
    }

    public var hasRequestedAuthorization: Bool {
        lock.lock()
        defer { lock.unlock() }
        return requestedAuthorization
    }

    public var scopeIndicator: ScreenRecordingScopeIndicator {
        lock.lock()
        defer { lock.unlock() }
        return ScreenRecordingScopeIndicator(
            status: currentStatus,
            captureScope: captureScope,
            displayId: scopedDisplayId,
            windowId: scopedWindowId,
            isLive: currentStatus == .authorized && captureScope != .none
        )
    }

    public var recoveryGuidance: ScreenRecordingRecoveryGuidance {
        Self.guidance(for: status)
    }

    public var fallback: ScreenRecordingFallback {
        let status = status
        let live = status == .authorized
        let explanation: String
        switch status {
        case .authorized:
            explanation = "Live capture is available."
        case .notDetermined:
            explanation =
                "Live capture has not been requested. Synthetic worlds and offline side tools are available."
        case .denied, .revokedMidRun:
            explanation =
                "Live capture is unavailable. Synthetic worlds and offline side tools remain fully usable, "
                + "and Pip will not prompt for Screen Recording again."
        case .unavailable:
            explanation =
                "Screen capture is unavailable on this host. Synthetic worlds and offline side tools remain usable."
        }
        return ScreenRecordingFallback(
            liveCaptureAvailable: live,
            syntheticWorldsAvailable: true,
            offlineSideToolsAvailable: true,
            explanation: explanation
        )
    }

    /// Read the live permission without ever prompting. A mid-run loss flips to
    /// `revokedMidRun`, clears scope and invokes the halt callback exactly once.
    @discardableResult
    public func refresh() -> ScreenRecordingStatus {
        var halt: ScreenRecordingHalt?
        lock.lock()
        guard probe.isCapturePlatformAvailable() else {
            currentStatus = .unavailable
            captureScope = .none
            scopedDisplayId = nil
            scopedWindowId = nil
            let result = currentStatus
            lock.unlock()
            return result
        }
        let granted = probe.preflight()
        if granted {
            // A user may grant access in System Settings at any time. Adopt it on the
            // next read without prompting; no request call is made here.
            currentStatus = .authorized
        } else if currentStatus == .authorized {
            if runActive {
                currentStatus = .revokedMidRun
                runActive = false
                captureScope = .none
                scopedDisplayId = nil
                scopedWindowId = nil
                halt = ScreenRecordingHalt(
                    reason: .revokedMidRun,
                    occurredAtMonotonicMs: clock(),
                    detail: Self.revocationDetail,
                    guidance: Self.guidance(for: .revokedMidRun)
                )
            } else {
                currentStatus = .denied
                captureScope = .none
                scopedDisplayId = nil
                scopedWindowId = nil
            }
        }
        // notDetermined, denied and revokedMidRun stay put while preflight is false.
        // None of them triggers a prompt from refresh().
        let result = currentStatus
        lock.unlock()
        if let halt {
            onCaptureHalted?(halt)
        }
        return result
    }

    /// The only call that may show the system prompt. It requires an explicit user
    /// action, a `notDetermined` status and that this controller has not asked before.
    /// Call it from the user's Start/live-capture action on the main thread.
    @discardableResult
    public func requestIfNeeded(userInitiated: Bool) -> ScreenRecordingStatus {
        lock.lock()
        guard probe.isCapturePlatformAvailable() else {
            currentStatus = .unavailable
            let result = currentStatus
            lock.unlock()
            return result
        }
        // A grant made in System Settings since the last read is adopted without
        // prompting; `requestAccess()` is reserved for a genuine notDetermined state.
        if probe.preflight() {
            currentStatus = .authorized
            let result = currentStatus
            lock.unlock()
            return result
        }
        if currentStatus == .authorized {
            lock.unlock()
            // Re-read the live permission so a revocation made in System Settings is
            // visible before a caller treats the status as current.
            return refresh()
        }
        let shouldRequest = userInitiated
            && currentStatus == .notDetermined
            && !requestedAuthorization
        if shouldRequest {
            requestedAuthorization = true
        }
        lock.unlock()

        guard shouldRequest else {
            return refresh()
        }

        let granted = probe.requestAccess()
        lock.lock()
        currentStatus = granted ? .authorized : .denied
        if !granted {
            captureScope = .none
            scopedDisplayId = nil
            scopedWindowId = nil
        }
        let result = currentStatus
        lock.unlock()
        return result
    }

    /// Mark the start of a capture run so a later preflight failure is classified as
    /// a mid-run revocation rather than an ordinary denial.
    @discardableResult
    public func beginRun() -> ScreenRecordingStatus {
        let current = refresh()
        lock.lock()
        runActive = current == .authorized
        lock.unlock()
        return current
    }

    public func endRun() {
        lock.lock()
        runActive = false
        captureScope = .none
        scopedDisplayId = nil
        scopedWindowId = nil
        lock.unlock()
    }

    /// Explicit notification from the capture path. Idempotent: a second call while
    /// already `revokedMidRun` does not re-fire the halt callback.
    @discardableResult
    public func noteMidRunRevocation(
        detail: String = ScreenRecordingPermissionController.revocationDetail
    ) -> ScreenRecordingStatus {
        lock.lock()
        if currentStatus == .revokedMidRun {
            let result = currentStatus
            lock.unlock()
            return result
        }
        currentStatus = .revokedMidRun
        runActive = false
        captureScope = .none
        scopedDisplayId = nil
        scopedWindowId = nil
        let halt = ScreenRecordingHalt(
            reason: .revokedMidRun,
            occurredAtMonotonicMs: clock(),
            detail: detail,
            guidance: Self.guidance(for: .revokedMidRun)
        )
        lock.unlock()
        onCaptureHalted?(halt)
        return .revokedMidRun
    }

    public func recordCaptureScope(
        captureScope: ScreenRecordingCaptureScope,
        displayId: String?,
        windowId: String?
    ) {
        lock.lock()
        self.captureScope = currentStatus == .authorized ? captureScope : .none
        scopedDisplayId = displayId
        scopedWindowId = windowId
        lock.unlock()
    }

    public func clearCaptureScope() {
        lock.lock()
        captureScope = .none
        scopedDisplayId = nil
        scopedWindowId = nil
        lock.unlock()
    }

    // MARK: Guidance

    public static func guidance(
        for status: ScreenRecordingStatus
    ) -> ScreenRecordingRecoveryGuidance {
        switch status {
        case .authorized:
            return ScreenRecordingRecoveryGuidance(
                status: .authorized,
                headline: "Screen Recording is authorized",
                steps: ["Pip captures only the display or window you scope."],
                settingsURLString: settingsURLString,
                canPromptAgain: false
            )
        case .notDetermined:
            return ScreenRecordingRecoveryGuidance(
                status: .notDetermined,
                headline: "Screen Recording has not been requested",
                steps: [
                    "Start a live run; Pip asks only at that moment.",
                    "Pip never requests the permission repeatedly in the background."
                ],
                settingsURLString: settingsURLString,
                canPromptAgain: true
            )
        case .denied:
            return ScreenRecordingRecoveryGuidance(
                status: .denied,
                headline: "Screen Recording is denied",
                steps: [
                    "Open System Settings > Privacy & Security > Screen Recording.",
                    "Enable Pip, then return to Pip; it re-reads the permission without prompting.",
                    "Synthetic worlds and offline side tools remain available."
                ],
                settingsURLString: settingsURLString,
                canPromptAgain: false
            )
        case .revokedMidRun:
            return ScreenRecordingRecoveryGuidance(
                status: .revokedMidRun,
                headline: "Screen Recording was revoked during a run",
                steps: [
                    "Capture stopped immediately and no frame was returned.",
                    "Re-enable Pip in System Settings > Privacy & Security > Screen Recording.",
                    "Start a new run so Pip re-reads the permission; it will not prompt automatically.",
                    "Synthetic worlds and offline side tools remain available."
                ],
                settingsURLString: settingsURLString,
                canPromptAgain: false
            )
        case .unavailable:
            return ScreenRecordingRecoveryGuidance(
                status: .unavailable,
                headline: "Screen capture is unavailable on this host",
                steps: [
                    "Use synthetic worlds and offline side tools.",
                    "No system permission was requested."
                ],
                settingsURLString: settingsURLString,
                canPromptAgain: false
            )
        }
    }
}
