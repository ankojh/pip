// Held mouse-button / modifier-key tracking and cleanup releases.
//
// Pip posts modifier presses and mouse-down events as part of shortcuts and drags.
// If Stop or Take Over arrives mid-shortcut or mid-drag, those presses must be
// balanced by cleanup key-up / mouse-up events *after* the cutoff. Cleanup releases
// are the only events allowed past inhibition; they are never task events.
//
// Already-posted events are audited, not claimed retractable: the report states
// what was released and explicitly records that earlier effects remain audited.
//
// Physical user input is tracked separately. It is observed so the safety report is
// honest, but Pip never synthesizes releases for keys the person is physically
// holding; their hardware state is theirs.

import CoreGraphics
import Foundation
import os

public enum HeldModifier: String, Codable, CaseIterable, Sendable {
    case shift
    case control
    case option
    case command
    case function

    /// The macOS virtual key code for this modifier. These are fixed modifier
    /// identities, not captured user keystrokes.
    public var virtualKeyCode: CGKeyCode {
        switch self {
        case .command: return 55
        case .shift: return 56
        case .option: return 58
        case .control: return 59
        case .function: return 63
        }
    }

    public var cgFlag: CGEventFlags {
        switch self {
        case .shift: return .maskShift
        case .control: return .maskControl
        case .option: return .maskAlternate
        case .command: return .maskCommand
        case .function: return .maskSecondaryFn
        }
    }
}

public enum HeldMouseButton: String, Codable, CaseIterable, Sendable {
    case left
    case right
    case middle

    public var cgButton: CGMouseButton {
        switch self {
        case .left: return .left
        case .right: return .right
        case .middle: return .center
        }
    }

    public var upEventType: CGEventType {
        switch self {
        case .left: return .leftMouseUp
        case .right: return .rightMouseUp
        case .middle: return .otherMouseUp
        }
    }
}

public struct CleanupReleaseReport: Equatable, Sendable {
    public let modifiersReleased: [HeldModifier]
    public let buttonsReleased: [HeldMouseButton]
    public let physicalModifiersObservedAtCutoff: [HeldModifier]
    public let physicalButtonsObservedAtCutoff: [HeldMouseButton]
    public let posterBound: Bool
    public let postedAtMS: Int
    public let alreadyPostedTaskEventsAudited: Bool

    public var releaseCount: Int {
        modifiersReleased.count + buttonsReleased.count
    }
}

public protocol HeldInputReleasePosting: AnyObject {
    func postModifierRelease(_ modifier: HeldModifier)
    func postMouseButtonRelease(_ button: HeldMouseButton, at point: DesktopLocation?)
}

/// Cleanup contract used by `NativeSafetyController`. It is invoked synchronously
/// on the detection thread, so implementations must do bounded work and must never
/// wait for Python, sockets, the UI main thread or tensor transfer.
public protocol CutoffCleanupPerforming: AnyObject {
    func releaseAllHeldInput(atMS: Int) -> CleanupReleaseReport
}

public final class ModifierAndButtonTracker: CutoffCleanupPerforming {
    private struct State {
        var pipModifiers: Set<HeldModifier> = []
        var pipButtons: Set<HeldMouseButton> = []
        var physicalModifiers: Set<HeldModifier> = []
        var physicalButtons: Set<HeldMouseButton> = []
        var cursor: DesktopLocation?
    }

    private let lock = OSAllocatedUnfairLock(uncheckedState: State())
    private let poster: HeldInputReleasePosting?
    private let clock: () -> Int

    public init(
        poster: HeldInputReleasePosting?,
        clock: @escaping () -> Int = ModifierAndButtonTracker.monotonicMS
    ) {
        self.poster = poster
        self.clock = clock
    }

    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }

    // MARK: Pip-held input

    public func noteModifierPressed(_ modifier: HeldModifier) {
        lock.withLockUnchecked { $0.pipModifiers.insert(modifier) }
    }

    public func noteModifierReleased(_ modifier: HeldModifier) {
        lock.withLockUnchecked { $0.pipModifiers.remove(modifier) }
    }

    public func noteButtonPressed(_ button: HeldMouseButton, at point: DesktopLocation?) {
        lock.withLockUnchecked { state in
            state.pipButtons.insert(button)
            if let point { state.cursor = point }
        }
    }

    public func noteButtonReleased(_ button: HeldMouseButton) {
        lock.withLockUnchecked { $0.pipButtons.remove(button) }
    }

    public func noteCursorLocation(_ point: DesktopLocation) {
        lock.withLockUnchecked { $0.cursor = point }
    }

    // MARK: Physical observation (listen-only)

    public func observePhysicalModifiers(flags: CGEventFlags) {
        lock.withLockUnchecked { state in
            for modifier in HeldModifier.allCases {
                if flags.contains(modifier.cgFlag) {
                    state.physicalModifiers.insert(modifier)
                } else {
                    state.physicalModifiers.remove(modifier)
                }
            }
        }
    }

    public func observePhysicalModifier(_ modifier: HeldModifier, isDown: Bool) {
        lock.withLockUnchecked { state in
            if isDown {
                state.physicalModifiers.insert(modifier)
            } else {
                state.physicalModifiers.remove(modifier)
            }
        }
    }

    public func observePhysicalButton(
        _ button: HeldMouseButton,
        isDown: Bool,
        at point: DesktopLocation?
    ) {
        lock.withLockUnchecked { state in
            if isDown {
                state.physicalButtons.insert(button)
            } else {
                state.physicalButtons.remove(button)
            }
            if let point { state.cursor = point }
        }
    }

    // MARK: Inspection

    public var pipHeldModifiers: Set<HeldModifier> {
        lock.withLockUnchecked { $0.pipModifiers }
    }

    public var pipHeldButtons: Set<HeldMouseButton> {
        lock.withLockUnchecked { $0.pipButtons }
    }

    public var physicalModifiers: Set<HeldModifier> {
        lock.withLockUnchecked { $0.physicalModifiers }
    }

    public var physicalButtons: Set<HeldMouseButton> {
        lock.withLockUnchecked { $0.physicalButtons }
    }

    public var hasHeldPipInput: Bool {
        lock.withLockUnchecked { !$0.pipModifiers.isEmpty || !$0.pipButtons.isEmpty }
    }

    /// Atomically clears Pip's held-input state, then posts only the matching
    /// cleanup releases. This is idempotent: a second call posts nothing.
    public func releaseAllHeldInput(atMS: Int) -> CleanupReleaseReport {
        let snapshot = lock.withLockUnchecked { state -> Snapshot in
            let modifiers = HeldModifier.allCases.filter { state.pipModifiers.contains($0) }
            let buttons = HeldMouseButton.allCases.filter { state.pipButtons.contains($0) }
            let physicalModifiers = HeldModifier.allCases.filter { state.physicalModifiers.contains($0) }
            let physicalButtons = HeldMouseButton.allCases.filter { state.physicalButtons.contains($0) }
            let cursor = state.cursor
            state.pipModifiers.removeAll(keepingCapacity: false)
            state.pipButtons.removeAll(keepingCapacity: false)
            return Snapshot(
                modifiers: modifiers,
                buttons: buttons,
                physicalModifiers: physicalModifiers,
                physicalButtons: physicalButtons,
                cursor: cursor
            )
        }

        var releasedModifiers: [HeldModifier] = []
        var releasedButtons: [HeldMouseButton] = []
        if let poster {
            for modifier in snapshot.modifiers {
                poster.postModifierRelease(modifier)
                releasedModifiers.append(modifier)
            }
            for button in snapshot.buttons {
                poster.postMouseButtonRelease(button, at: snapshot.cursor)
                releasedButtons.append(button)
            }
        }

        return CleanupReleaseReport(
            modifiersReleased: releasedModifiers,
            buttonsReleased: releasedButtons,
            physicalModifiersObservedAtCutoff: snapshot.physicalModifiers,
            physicalButtonsObservedAtCutoff: snapshot.physicalButtons,
            posterBound: poster != nil,
            postedAtMS: clock(),
            alreadyPostedTaskEventsAudited: true
        )
    }

    private struct Snapshot {
        let modifiers: [HeldModifier]
        let buttons: [HeldMouseButton]
        let physicalModifiers: [HeldModifier]
        let physicalButtons: [HeldMouseButton]
        let cursor: DesktopLocation?
    }
}

// MARK: - CoreGraphics cleanup poster

/// Posts only key-up and mouse-up cleanup events. It refuses to post anything that
/// is not a release, so this type cannot become a second dispatch surface.
public final class CoreGraphicsHeldInputReleasePoster: HeldInputReleasePosting {
    private let stamp: HIDEventStamp

    public init(stamp: HIDEventStamp = .random(origin: .actuator)) {
        self.stamp = stamp
    }

    public func postModifierRelease(_ modifier: HeldModifier) {
        let source = CGEventSource(stateID: .hidSystemState)
        if let source { CGEventSourceSetUserData(source, stamp.userData) }
        guard let event = CGEvent(
            keyboardEventSource: source,
            virtualKey: modifier.virtualKeyCode,
            keyDown: false
        ) else {
            return
        }
        event.flags = CGEventFlags(rawValue: 0)
        event.setIntegerValueField(.eventSourceUserData, value: stamp.userData)
        event.post(tap: .cghidEventTap)
    }

    public func postMouseButtonRelease(_ button: HeldMouseButton, at point: DesktopLocation?) {
        let location: CGPoint
        if let point, point.isValid {
            location = CGPoint(x: point.x, y: point.y)
        } else {
            location = CGEvent(source: nil)?.location ?? .zero
        }
        let source = CGEventSource(stateID: .hidSystemState)
        if let source { CGEventSourceSetUserData(source, stamp.userData) }
        guard let event = CGEvent(
            mouseEventSource: source,
            mouseType: button.upEventType,
            mouseCursorPosition: location,
            mouseButton: button.cgButton
        ) else {
            return
        }
        event.setIntegerValueField(.eventSourceUserData, value: stamp.userData)
        event.post(tap: .cghidEventTap)
    }
}
