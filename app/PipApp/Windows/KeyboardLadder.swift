// The keyboard depth ladder (PLAN §02 Windowing, auto-dodge, and keyboard ladder).
//
// One pure state machine owns the L0→L3 depth for the native shell:
//
//   ⌘,  / ⌘K → L1 quick controls      ⌘I   → L2 step drawer
//   ⌘⇧I      → L3 stage tuning        ⌘⇧L  → L4 side tools (unavailable until M5)
//   Esc      → peel back one level (L3 → L2 → L1 → L0)
//   ⌘.       → emergency Stop, reachable even while L2 has focus
//
// Selection and pause state are never cleared by a depth change, so closing and
// re-opening a deeper surface returns to the same step. L4 is deliberately not a
// depth: the shortcut reports a typed unavailable notice instead of opening an
// empty workbench. AppKit maps NSEvents to `PipKeyChord` and asks
// `PipShortcutRouter`; XCTest exercises the ladder directly. M1 binds these chords
// with a local event monitor while Pip's panel is key; a system-wide chord requires
// an authorized event tap and belongs to the native Stop/Take Over boundary (M3·2).

import Foundation

// MARK: - Depth

public enum PipDepth: Int, Codable, CaseIterable, Identifiable, Comparable {
    case l0 = 0
    case l1 = 1
    case l2 = 2
    case l3 = 3

    public var id: Int { rawValue }

    public var label: String {
        switch self {
        case .l0: return "L0"
        case .l1: return "L1"
        case .l2: return "L2"
        case .l3: return "L3"
        }
    }

    public var displayName: String {
        switch self {
        case .l0: return "Minimal bar"
        case .l1: return "Quick controls"
        case .l2: return "Step & run drawer"
        case .l3: return "Stage tuning"
        }
    }

    public static func < (lhs: PipDepth, rhs: PipDepth) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

// MARK: - Shortcuts

public enum PipShortcut: String, Codable, CaseIterable {
    case toggleQuickControls = "toggle_quick_controls"
    case openStepDrawer = "open_step_drawer"
    case openStageTuning = "open_stage_tuning"
    case openSideTools = "open_side_tools"
    case stop
    case escape

    /// Every chord that triggers this action, for help text and accessibility.
    public var chords: [String] {
        switch self {
        case .toggleQuickControls: return ["⌘,", "⌘K"]
        case .openStepDrawer: return ["⌘I"]
        case .openStageTuning: return ["⌘⇧I"]
        case .openSideTools: return ["⌘⇧L"]
        case .stop: return ["⌘."]
        case .escape: return ["Esc"]
        }
    }

    public var accessibleName: String {
        switch self {
        case .toggleQuickControls: return "Toggle quick controls, Command comma or Command K"
        case .openStepDrawer: return "Open step and run drawer, Command I"
        case .openStageTuning: return "Open stage tuning, Command Shift I"
        case .openSideTools: return "Open side tools, Command Shift L"
        case .stop: return "Stop the run, Command period"
        case .escape: return "Close one level, Escape"
        }
    }
}

/// Normalized key event, independent of AppKit.
public struct PipKeyChord: Equatable {
    public let key: String
    public let command: Bool
    public let shift: Bool
    public let option: Bool
    public let control: Bool
    public let keyCode: UInt16?

    public init(
        key: String,
        command: Bool = false,
        shift: Bool = false,
        option: Bool = false,
        control: Bool = false,
        keyCode: UInt16? = nil
    ) {
        self.key = key.lowercased()
        self.command = command
        self.shift = shift
        self.option = option
        self.control = control
        self.keyCode = keyCode
    }
}

public enum PipShortcutRouter {
    /// Escape key code on macOS; also accepted as text so tests and other hosts can
    /// express the key without AppKit.
    public static let escapeKeyCode: UInt16 = 53

    public static func shortcut(for chord: PipKeyChord) -> PipShortcut? {
        if chord.keyCode == escapeKeyCode || chord.key == "escape" || chord.key == "\u{1b}" {
            return .escape
        }
        guard chord.command, !chord.control, !chord.option else { return nil }
        switch (chord.key, chord.shift) {
        case (",", false), ("k", false):
            return .toggleQuickControls
        case ("i", false):
            return .openStepDrawer
        case ("i", true):
            return .openStageTuning
        case ("l", true):
            return .openSideTools
        case (".", false):
            return .stop
        default:
            return nil
        }
    }
}

// MARK: - Outcomes

public enum PipLadderOutcome: Equatable {
    case depthChanged(from: PipDepth, to: PipDepth, notice: String?)
    case stopRequested
    case unavailable(surface: String, reason: String)
    case unchanged(PipDepth, notice: String?)
}

// MARK: - Ladder

public struct PipKeyboardLadder: Equatable {
    /// L4 side tools are M5+; the shortcut must explain that instead of opening an
    /// empty workbench.
    public static let sideToolsUnavailableReason =
        "Side Tools (L4) arrive in M5. Nothing is opened until a workbench exists."
    /// L3 stage controls belong to M1·3; the ladder can still show the L3 container
    /// so Esc depth behavior is exercised end to end.
    public static let stageTuningNotice =
        "Stage tuning controls arrive in M1·3. The L3 container is visible; controls are not wired yet."
    /// The exact backtracking sequence asserted by the ladder test.
    public static let escapeDepthBacktrack: [PipDepth] = [.l3, .l2, .l1, .l0]

    public private(set) var depth: PipDepth
    public private(set) var selectedStepId: String?
    public private(set) var isPaused: Bool
    public private(set) var lastNotice: String?

    public init(
        depth: PipDepth = .l0,
        selectedStepId: String? = nil,
        isPaused: Bool = false
    ) {
        self.depth = depth
        self.selectedStepId = selectedStepId
        self.isPaused = isPaused
        self.lastNotice = nil
    }

    /// Keep the drawer's current step and pause state when a depth change happens.
    /// Passing `nil` for `selectedStepId` preserves the existing selection.
    public mutating func preserveContext(selectedStepId: String?, isPaused: Bool) {
        if let selectedStepId {
            self.selectedStepId = selectedStepId
        }
        self.isPaused = isPaused
    }

    @discardableResult
    public mutating func handle(_ shortcut: PipShortcut) -> PipLadderOutcome {
        switch shortcut {
        case .toggleQuickControls:
            let target: PipDepth = depth == .l1 ? .l0 : .l1
            return change(to: target, notice: nil)
        case .openStepDrawer:
            guard depth != .l2 else {
                return unchanged(notice: nil)
            }
            return change(to: .l2, notice: nil)
        case .openStageTuning:
            guard depth != .l3 else {
                return unchanged(notice: nil)
            }
            return change(to: .l3, notice: Self.stageTuningNotice)
        case .openSideTools:
            lastNotice = Self.sideToolsUnavailableReason
            return .unavailable(
                surface: "Side Tools (L4)",
                reason: Self.sideToolsUnavailableReason
            )
        case .stop:
            lastNotice = "Stop requested"
            return .stopRequested
        case .escape:
            return escape()
        }
    }

    private mutating func escape() -> PipLadderOutcome {
        switch depth {
        case .l0:
            return unchanged(notice: nil)
        case .l1:
            return change(to: .l0, notice: nil)
        case .l2:
            return change(to: .l1, notice: nil)
        case .l3:
            return change(to: .l2, notice: nil)
        }
    }

    private mutating func change(to target: PipDepth, notice: String?) -> PipLadderOutcome {
        let previous = depth
        depth = target
        lastNotice = notice
        return .depthChanged(from: previous, to: target, notice: notice)
    }

    private mutating func unchanged(notice: String?) -> PipLadderOutcome {
        lastNotice = notice
        return .unchanged(depth, notice: notice)
    }
}
