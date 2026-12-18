// Pip v2 · Chat·4 pop-out pane window.
//
// Detaches one inspector tab into a standard resizable macOS window so the user
// can watch the chat and a detail pane side by side. Pop-outs are tracked with
// weak references only: closing or releasing a controller never leaves a dead
// window behind, and the app never retains a pop-out the user closed.

import AppKit
import SwiftUI

@MainActor
public final class PopoutPaneWindowController: NSWindowController, NSWindowDelegate {
    public let chatTab: ChatInspectorTab

    private static var registry: [WeakBox] = []
    private final class WeakBox {
        weak var value: PopoutPaneWindowController?
        init(_ value: PopoutPaneWindowController?) {
            self.value = value
        }
    }

    /// Number of pop-outs still alive. Dead entries are pruned on read.
    public static var livePopoutCount: Int {
        registry.removeAll { $0.value == nil }
        return registry.count
    }

    public init(
        store: PipChatStore,
        tab: ChatInspectorTab,
        openWorkbench: ((L4WorkbenchTab) -> Void)?
    ) {
        self.chatTab = tab

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 460, height: 660),
            styleMask: [.titled, .closable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Pip — \(tab.title)"
        window.minSize = NSSize(width: 340, height: 400)
        window.isReleasedWhenClosed = false

        super.init(window: window)

        window.delegate = self
        window.contentViewController = NSHostingController(
            rootView: PopoutPaneRootView(
                store: store,
                tab: tab,
                openWorkbench: openWorkbench
            ).pipThemeProvider()
        )
        Self.registry.append(WeakBox(self))
    }

    @available(*, unavailable)
    public required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    /// Show the pop-out window.
    public func present() {
        window?.center()
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
    }

    public func closePopout() {
        window?.close()
    }

    // MARK: - NSWindowDelegate

    public func windowWillClose(_ notification: Notification) {
        // The window releases its content view; the weak registry entry goes
        // stale as soon as the caller drops its reference.
    }
}

/// The SwiftUI root of a pop-out window: the shared pane body without the
/// docked container chrome (divider and tab bar are rendered for context).
struct PopoutPaneRootView: View {
    @Environment(\.pipTheme) private var theme
    let store: PipChatStore
    let tab: ChatInspectorTab
    let openWorkbench: ((L4WorkbenchTab) -> Void)?

    var body: some View {
        VStack(spacing: 0) {
            paneBody
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    @ViewBuilder
    private var paneBody: some View {
        switch tab {
        case .context:
            ContextInspectorPaneView(store: store)
        case .reasoning:
            ReasoningInspectorPaneView(store: store)
        case .tools:
            ToolsInspectorPaneView(store: store)
        case .settings:
            SettingsInspectorPaneView(store: store)
        case .learn:
            LearnInspectorPaneView(store: store, openWorkbench: openWorkbench)
        }
    }
}
