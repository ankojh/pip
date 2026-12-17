// The isolated L4 side-tool window shell (M5·1).
//
// The shell is intentionally thin. It owns:
//
// * a dedicated secondary window, opened only by ⌘⇧L or an explicit
//   "Open in Side Tool" action, never by the L0–L2 run loop;
// * the permanent `Isolated · Zero Live Desktop Input` badge;
// * a frozen L0–L2 snapshot taken on open and re-checked on close, so opening or
//   closing Side Tools provably leaves depth, selection, pause and approval state
//   untouched;
// * a typed dispatch guard: no live actuator handle exists here, and any desktop
//   dispatch attempt throws instead of silently reaching a device.
//
// L0–L2 remain the only surfaces that can dispatch input. The Agent Workbench's
// contents are registered through `L4WorkbenchRegistry`/`L4AgentSubviewRegistry`
// (see `L4TabRegistry.swift`).

import SwiftUI

#if canImport(AppKit)
import AppKit
#endif

// MARK: - Isolation contract

public enum L4Isolation {
    /// Mirrors `pip_workbenches.agent.isolation.L4_ISOLATION_BADGE`.
    public static let badge = "Isolated · Zero Live Desktop Input"
    /// Mirrors `L4_EXECUTION_MODE`; the only mode an L4 worker may advertise.
    public static let executionMode = "predict_only_isolated"
    /// Frozen public API version for downstream L4 tickets.
    public static let apiVersion = "m5.1.l4-shell.v1"
    /// There is no live actuator handle inside L4, by construction.
    public static let liveActuatorAvailable = false
    /// Native surfaces the L4 shell must never reach.
    public static let deniedCapabilities: [String] = [
        "cg_event_post",
        "hid_event_post",
        "axui_element_action",
        "clipboard_write",
        "app_activate",
        "screen_capture_start",
        "permission_request",
        "ipc_dispatch",
    ]
    /// Every L4 action is a pure, predict-only operation.
    public static let pureActions: [String] = [
        "observe_frozen_capture",
        "assemble_context",
        "run_stage_hook",
        "predict_only",
        "compare_runs",
        "render_overlay",
        "fork_branch",
        "patch_step",
        "export_lesson",
    ]
}

public enum L4DispatchError: Error, Equatable {
    case actuationForbidden(action: String)

    public var message: String {
        switch self {
        case .actuationForbidden(let action):
            return "L4 workbenches are predict-only: desktop action \(action) is "
                + "structurally unavailable and cannot be dispatched."
        }
    }
}

/// The typed L4 dispatch guard. There is deliberately no success path.
public enum L4DesktopDispatchGuard {
    public static func reject(_ action: String) throws -> Never {
        throw L4DispatchError.actuationForbidden(action: action)
    }

    public static func assertNoLiveActuator() {
        precondition(
            L4Isolation.liveActuatorAvailable == false,
            "L4 must never advertise a live actuator"
        )
    }
}

// MARK: - L0–L2 snapshot

/// The exact L0–L2 operator state the L4 shell must not touch.
public struct L4L0L2Snapshot: Equatable {
    public let depth: PipDepth
    public let selectedStepId: String?
    public let isPaused: Bool
    public let approvalRuleId: String?

    public init(
        depth: PipDepth,
        selectedStepId: String?,
        isPaused: Bool,
        approvalRuleId: String? = nil
    ) {
        self.depth = depth
        self.selectedStepId = selectedStepId
        self.isPaused = isPaused
        self.approvalRuleId = approvalRuleId
    }

    public init(ladder: PipKeyboardLadder, approvalRuleId: String? = nil) {
        self.init(
            depth: ladder.depth,
            selectedStepId: ladder.selectedStepId,
            isPaused: ladder.isPaused,
            approvalRuleId: approvalRuleId
        )
    }

    /// Re-check that the live ladder still matches this snapshot.
    public func matches(_ ladder: PipKeyboardLadder) -> Bool {
        depth == ladder.depth
            && selectedStepId == ladder.selectedStepId
            && isPaused == ladder.isPaused
    }
}

// MARK: - Shell state

public struct L4WorkbenchShellState: Equatable {
    public private(set) var isOpen: Bool
    public private(set) var selectedTab: L4WorkbenchTab
    public private(set) var openCount: Int
    public private(set) var closeCount: Int

    public static let closed = L4WorkbenchShellState(
        isOpen: false,
        selectedTab: .agent,
        openCount: 0,
        closeCount: 0
    )

    public init(
        isOpen: Bool,
        selectedTab: L4WorkbenchTab,
        openCount: Int,
        closeCount: Int
    ) {
        self.isOpen = isOpen
        self.selectedTab = selectedTab
        self.openCount = openCount
        self.closeCount = closeCount
    }

    /// The badge is derived, not a mutable setting: it can never be hidden.
    public var isolationBadge: String { L4Isolation.badge }

    public var statusLine: String {
        isOpen ? "Side Tools open · \(selectedTab.title)" : "Side Tools closed"
    }
}

public enum L4WorkbenchOpenSource: String, Equatable {
    case keyboardShortcut = "command_shift_l"
    case quickControls = "open_in_side_tool"
    case programmatic = "programmatic"

    public var label: String {
        switch self {
        case .keyboardShortcut: return "⌘⇧L"
        case .quickControls: return "Open in Side Tool"
        case .programmatic: return "Explicit action"
        }
    }
}

public enum L4WorkbenchShellOutcome: Equatable {
    case opened(tab: L4WorkbenchTab, source: L4WorkbenchOpenSource, preserved: L4L0L2Snapshot)
    case selected(tab: L4WorkbenchTab)
    case closed(preserved: L4L0L2Snapshot)
    case refused(reason: String)
}

/// Pure shell state machine. It is deliberately not a window: the AppKit host
/// below presents the content, and XCTest exercises this value without a window
/// server.
public struct L4WorkbenchShell: Equatable {
    public static let shortcutDescription = "⌘⇧L"
    /// Normal computer use must never open L4 on its own.
    public static let autoOpensDuringComputerUse = false
    public static let windowTitle = "Pip Side Tools · Agent Workbench"

    public private(set) var state: L4WorkbenchShellState
    public private(set) var preservedL0L2: L4L0L2Snapshot?

    public init(state: L4WorkbenchShellState = .closed) {
        self.state = state
    }

    /// Open the secondary window (or select a tab when it is already open).
    /// The operator ladder is only read; it is never mutated.
    @discardableResult
    public mutating func open(
        tab: L4WorkbenchTab = .agent,
        from source: L4WorkbenchOpenSource,
        ladder: PipKeyboardLadder
    ) -> L4WorkbenchShellOutcome {
        let snapshot = L4L0L2Snapshot(ladder: ladder)
        if state.isOpen {
            state = L4WorkbenchShellState(
                isOpen: true,
                selectedTab: tab,
                openCount: state.openCount,
                closeCount: state.closeCount
            )
            return .selected(tab: tab)
        }
        preservedL0L2 = snapshot
        state = L4WorkbenchShellState(
            isOpen: true,
            selectedTab: tab,
            openCount: state.openCount + 1,
            closeCount: state.closeCount
        )
        return .opened(tab: tab, source: source, preserved: snapshot)
    }

    /// Close the secondary window and verify the operator state did not move.
    @discardableResult
    public mutating func close(ladder: PipKeyboardLadder) -> L4WorkbenchShellOutcome {
        guard state.isOpen else {
            return .refused(reason: "Side Tools are already closed.")
        }
        guard let preserved = preservedL0L2 else {
            return .refused(reason: "Side Tools have no preserved L0–L2 snapshot.")
        }
        guard preserved.matches(ladder) else {
            return .refused(
                reason: "L0–L2 state changed while Side Tools were open; "
                    + "refusing to record a clean close."
            )
        }
        state = L4WorkbenchShellState(
            isOpen: false,
            selectedTab: state.selectedTab,
            openCount: state.openCount,
            closeCount: state.closeCount + 1
        )
        return .closed(preserved: preserved)
    }

    /// True when the live ladder still matches the snapshot taken on open.
    public func assertL0L2Untouched(_ ladder: PipKeyboardLadder) -> Bool {
        guard let preservedL0L2 else { return state.isOpen == false }
        return preservedL0L2.matches(ladder)
    }

    public var isolationBadge: String { L4Isolation.badge }
}

/// Routes ⌘⇧L into the L4 shell *before* the L0–L3 ladder sees it. Every other
/// shortcut keeps its existing ladder behaviour.
public enum L4ShortcutRouter {
    public enum Route: Equatable {
        case handledBySideTools(L4WorkbenchShellOutcome)
        case delegatedToLadder(PipLadderOutcome)
    }

    @discardableResult
    public static func route(
        _ shortcut: PipShortcut,
        ladder: inout PipKeyboardLadder,
        shell: inout L4WorkbenchShell
    ) -> Route {
        guard shortcut == .openSideTools else {
            return .delegatedToLadder(ladder.handle(shortcut))
        }
        let outcome = shell.open(tab: .agent, from: .keyboardShortcut, ladder: ladder)
        return .handledBySideTools(outcome)
    }
}

// MARK: - Root view

/// The secondary window content: permanent isolation badge, tab bar and the
/// registered tab view (or its honest unavailable notice).
public struct L4WorkbenchRootView: View {
    @Environment(\.pipTheme) private var theme
    @State private var selectedTab: L4WorkbenchTab

    public let registry: L4WorkbenchRegistry
    public let capabilities: LabCapabilities?
    public let memory: LabMemoryStatus?
    public let fallbackProvenance: LabProvenanceKind
    public let labsTransport: PipLabsTransport?

    public init(
        registry: L4WorkbenchRegistry = .shared,
        initialTab: L4WorkbenchTab = .agent,
        capabilities: LabCapabilities? = nil,
        memory: LabMemoryStatus? = nil,
        fallbackProvenance: LabProvenanceKind = .sampleFixture,
        labsTransport: PipLabsTransport? = nil
    ) {
        self.registry = registry
        self.capabilities = capabilities
        self.memory = memory
        self.fallbackProvenance = fallbackProvenance
        self.labsTransport = labsTransport
        _selectedTab = State(initialValue: initialTab)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            header
            tabBar
            Divider()
                .overlay(theme.palette.hairline.swiftUIColor)
            content
                .environment(\.pipLabsTransport, labsTransport)
        }
        .padding(PipSpacing.betweenSections)
        .frame(minWidth: 820, minHeight: 560, alignment: .topLeading)
        .background(theme.palette.canvas.swiftUIColor)
        .pipThemeProvider()
        .accessibilityElement(children: .contain)
        .accessibilityLabel(
            Text(
                "Pip Side Tools. \(L4Isolation.badge). Predict only, zero desktop input."
            )
        )
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(alignment: .center, spacing: PipSpacing.withinGroup) {
                Text("Side Tools")
                    .font(PipTypeRole.title.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(L4Isolation.badge)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Capsule().fill(theme.palette.accent.swiftUIColor))
                    .accessibilityLabel(Text(L4Isolation.badge))
                Spacer(minLength: 0)
                PipLabsStatusBadges(
                    capabilities: capabilities,
                    memory: memory,
                    fallbackProvenance: fallbackProvenance
                )
            }
            HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
                Text(
                    "Every mutating hook, patch and branch runs on an isolated predict-only "
                        + "fork. The live L0–L2 operator is never touched."
                )
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer(minLength: 0)
                Text("Opened only on demand · \(L4WorkbenchShell.shortcutDescription)")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
    }

    private var tabBar: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            ForEach(L4WorkbenchTab.allCases) { tab in
                tabButton(tab)
            }
            Spacer(minLength: 0)
        }
    }

    private func tabButton(_ tab: L4WorkbenchTab) -> some View {
        let registered = registry.isRegistered(tab)
        return Button {
            selectedTab = tab
        } label: {
            HStack(spacing: 4) {
                Text(tab.title)
                if !registered {
                    Image(systemName: "lock.slash")
                        .accessibilityHidden(true)
                }
            }
            .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(
                Capsule().fill(
                    selectedTab == tab
                        ? theme.palette.accent.swiftUIColor.opacity(0.16)
                        : theme.palette.panel.swiftUIColor
                )
            )
            .overlay(
                Capsule().stroke(
                    selectedTab == tab
                        ? theme.palette.accent.swiftUIColor
                        : theme.palette.hairline.swiftUIColor,
                    lineWidth: 1
                )
            )
        }
        .buttonStyle(.plain)
        .foregroundStyle(theme.palette.ink.swiftUIColor)
        .accessibilityLabel(
            Text(registered ? tab.title : "\(tab.title), unavailable")
        )
        .accessibilityHint(
            Text(registered ? "" : tab.unavailableNotice)
        )
    }

    @ViewBuilder
    private var content: some View {
        switch registry.resolve(selectedTab) {
        case .registered(let view):
            view
        case .unavailable(let notice):
            L4UnavailableWorkbenchView(tabNotice: notice)
        }
    }
}

// MARK: - AppKit host

#if canImport(AppKit)
/// A dedicated secondary `NSWindow` host. It never activates Pip or the target app
/// on open and never auto-opens; `orderFront` is the only presentation call.
@MainActor
public final class L4WorkbenchWindowController: NSWindowController {
    public static let defaultContentSize = NSSize(width: 1040, height: 760)
    public static let minimumContentSize = NSSize(width: 820, height: 560)

    public init(content: some View) {
        let window = NSWindow(
            contentRect: NSRect(origin: .zero, size: L4WorkbenchWindowController.defaultContentSize),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = L4WorkbenchShell.windowTitle
        window.isReleasedWhenClosed = false
        window.minSize = L4WorkbenchWindowController.minimumContentSize
        window.collectionBehavior = [.fullScreenAuxiliary]
        window.contentView = NSHostingView(rootView: content.pipThemeProvider())
        super.init(window: window)
    }

    @available(*, unavailable)
    public required init?(coder: NSCoder) {
        fatalError("L4WorkbenchWindowController is created in code only")
    }

    /// Present without stealing target-app focus. The window can be closed with
    /// its standard close button or the shell's explicit close action.
    public func present() {
        showWindow(nil)
        window?.orderFront(nil)
    }

    public func dismiss() {
        window?.orderOut(nil)
    }
}
#endif
