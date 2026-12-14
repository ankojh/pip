// Registration and geometry contract for excluding Pip's own windows from capture
// (M1·1).
//
// What this file proves: every Pip surface that can appear on screen is registered
// with a stable role, a live window number and its current frame, so the native
// capture path has one authoritative list to filter against.
//
// What this file does NOT prove: pixel-level exclusion. Registering a window and
// setting the legacy sharing hint is not ScreenCaptureKit proof. M3·1 owns the
// `SCContentFilter`/`SCStream` verification that captured pixels never contain a Pip
// window; until then the shell must never claim "excluded from capture" as measured
// evidence. The registry deliberately keeps a written note on every registration so
// a later reader cannot mistake registration for proof.

import CoreGraphics
import Foundation

#if canImport(AppKit)
import AppKit
#endif

public enum PipWindowRole: String, Codable, CaseIterable {
    case l0Bar = "l0_bar"
    case l1Popover = "l1_popover"
    case l2Drawer = "l2_drawer"
    case l3Inspector = "l3_inspector"
    case stageNotice = "stage_notice"
}

public struct PipExcludedWindow: Equatable {
    public let windowNumber: UInt32
    public let role: PipWindowRole
    public let frame: CGRect
    public let registeredAtMonotonicMS: Int
    /// Always `M3·1`: the milestone that must prove real pixel exclusion.
    public let pixelProofOwner: String

    public init(
        windowNumber: UInt32,
        role: PipWindowRole,
        frame: CGRect,
        registeredAtMonotonicMS: Int,
        pixelProofOwner: String = PipCaptureExclusionRegistry.pixelProofOwner
    ) {
        self.windowNumber = windowNumber
        self.role = role
        self.frame = frame
        self.registeredAtMonotonicMS = registeredAtMonotonicMS
        self.pixelProofOwner = pixelProofOwner
    }
}

public final class PipCaptureExclusionRegistry {
    /// M3·1 owns capture filters and the pixel-level proof.
    public static let pixelProofOwner = "M3·1"
    public static let registrationNote =
        "registration and geometry only; captured-pixel exclusion is proved in M3·1"

    private let lock = NSLock()
    private var windows: [UInt32: PipExcludedWindow] = [:]
    private let clock: () -> Int

    public init(clock: @escaping () -> Int = PipCaptureExclusionRegistry.monotonicMS) {
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    @discardableResult
    public func register(
        windowNumber: UInt32,
        role: PipWindowRole,
        frame: CGRect
    ) -> PipExcludedWindow {
        let registration = PipExcludedWindow(
            windowNumber: windowNumber,
            role: role,
            frame: frame,
            registeredAtMonotonicMS: clock()
        )
        lock.lock()
        windows[windowNumber] = registration
        lock.unlock()
        return registration
    }

    public func updateFrame(windowNumber: UInt32, frame: CGRect) {
        lock.lock()
        defer { lock.unlock() }
        guard let existing = windows[windowNumber] else { return }
        windows[windowNumber] = PipExcludedWindow(
            windowNumber: existing.windowNumber,
            role: existing.role,
            frame: frame,
            registeredAtMonotonicMS: existing.registeredAtMonotonicMS
        )
    }

    public func unregister(windowNumber: UInt32) {
        lock.lock()
        windows.removeValue(forKey: windowNumber)
        lock.unlock()
    }

    public func unregisterAll() {
        lock.lock()
        windows.removeAll()
        lock.unlock()
    }

    public func isRegistered(windowNumber: UInt32) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return windows[windowNumber] != nil
    }

    /// Stable snapshot ordered by window number, safe to hand to a capture filter.
    public func snapshot() -> [PipExcludedWindow] {
        lock.lock()
        defer { lock.unlock() }
        return windows.values.sorted { $0.windowNumber < $1.windowNumber }
    }

    /// Registered window numbers in the same order as `snapshot()`.
    public func windowNumbers() -> [UInt32] {
        snapshot().map(\.windowNumber)
    }

    /// Frames for auto-dodge collision checks against Pip's own overlays.
    public func frames(for role: PipWindowRole) -> [CGRect] {
        snapshot().filter { $0.role == role }.map(\.frame)
    }
}

#if canImport(AppKit)
public extension PipCaptureExclusionRegistry {
    /// Register a live AppKit window. `sharingType = .none` is a legacy best-effort
    /// hint; it is not the ScreenCaptureKit exclusion proof owned by M3·1.
    @MainActor
    @discardableResult
    func register(window: NSWindow, role: PipWindowRole) -> PipExcludedWindow {
        window.sharingType = .none
        return register(
            windowNumber: UInt32(window.windowNumber),
            role: role,
            frame: window.frame
        )
    }

    @MainActor
    func updateFrame(of window: NSWindow) {
        updateFrame(windowNumber: UInt32(window.windowNumber), frame: window.frame)
    }
}
#endif
