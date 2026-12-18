// Pip v2 · Chat·3 standard macOS chat window host.
//
// A resizable, Dock-visible NSWindow with a unified toolbar and the 3-pane
// SwiftUI workspace inside. This file is deliberately the only AppKit surface of
// the Chat layer (plus its menu integration in Chat·5): it never touches
// ScreenCaptureKit, HID, an event tap or any computer-use permission.

import AppKit
import SwiftUI

@MainActor
/// Where the chat window opens: the whole visible area of the screen (not
/// macOS full-screen mode). Pure and unit-tested in `PipChatInspectorTests`.
public enum PipChatWindowSizing {
    public static let minimumSize = NSSize(width: 820, height: 560)
    public static let fallbackSize = NSSize(width: 1240, height: 820)

    public static func initialFrame(visibleFrame: NSRect?) -> NSRect {
        guard let visibleFrame, visibleFrame.width > 0, visibleFrame.height > 0 else {
            return NSRect(origin: .zero, size: fallbackSize)
        }
        return NSRect(
            x: visibleFrame.minX,
            y: visibleFrame.minY,
            width: max(minimumSize.width, visibleFrame.width),
            height: max(minimumSize.height, visibleFrame.height)
        )
    }
}

public final class PipChatWindowController: NSWindowController, NSToolbarDelegate {
    public let store: PipChatStore
    private var keyMonitor: Any?
    private let onRestartEngine: (() -> Void)?
    private let onOpenWorkbench: ((L4WorkbenchTab) -> Void)?
    private let l4TabRegistry: L4WorkbenchRegistry?

    private enum ToolbarIdentifier {
        static let sidebar = NSToolbarItem.Identifier("pip.chat.sidebar")
        static let newThread = NSToolbarItem.Identifier("pip.chat.newThread")
        static let labs = NSToolbarItem.Identifier("pip.chat.labs")
        static let inspector = NSToolbarItem.Identifier("pip.chat.inspector")
    }

    public init(
        store: PipChatStore,
        onRestartEngine: (() -> Void)? = nil,
        onOpenWorkbench: ((L4WorkbenchTab) -> Void)? = nil,
        l4TabRegistry: L4WorkbenchRegistry? = nil
    ) {
        self.store = store
        self.onRestartEngine = onRestartEngine
        self.onOpenWorkbench = onOpenWorkbench
        self.l4TabRegistry = l4TabRegistry

        let window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1240, height: 820),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "Pip"
        window.minSize = PipChatWindowSizing.minimumSize
        window.isReleasedWhenClosed = false
        window.titlebarAppearsTransparent = false

        super.init(window: window)

        let content = PipChatWorkspaceView(
            store: store,
            onRestartEngine: onRestartEngine,
            openWorkbench: onOpenWorkbench,
            l4TabRegistry: l4TabRegistry
        )
        .pipThemeProvider()
        let hosting = NSHostingController(rootView: content)
        // Don't let SwiftUI's ideal content size shrink the window.
        hosting.sizingOptions = []
        window.contentViewController = hosting
        // Open filling the screen (menu bar and Dock stay visible), every launch.
        window.setFrame(
            PipChatWindowSizing.initialFrame(
                visibleFrame: (NSScreen.main ?? NSScreen.screens.first)?.visibleFrame
            ),
            display: false
        )

        let toolbar = NSToolbar(identifier: "PipChatToolbar")
        toolbar.delegate = self
        toolbar.displayMode = .iconOnly
        toolbar.allowsUserCustomization = false
        window.toolbar = toolbar
        window.toolbarStyle = .unified

        installKeyMonitor()
    }

    @available(*, unavailable)
    public required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    deinit {
        if let keyMonitor {
            NSEvent.removeMonitor(keyMonitor)
        }
    }

    /// Bring the chat window to the front.
    public func presentChat() {
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Detach the active inspector tab into its own window (⌘⇧I).
    public func popOutInspector() {
        let popout = PopoutPaneWindowController(
            store: store,
            tab: store.inspectorTab,
            openWorkbench: onOpenWorkbench
        )
        popout.present()
    }

    // MARK: - Keyboard shortcuts (⌘N, ⌘I, ⌘⌥S, ⌘⇧L, ⌘1–⌘4)

    private func installKeyMonitor() {
        keyMonitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { [weak self] event in
            guard let self, let window = self.window else { return event }
            guard NSApp.keyWindow === window else { return event }
            let flags = event.modifierFlags.intersection(.deviceIndependentFlagsMask)
            guard flags.contains(.command) else { return event }
            guard let key = event.charactersIgnoringModifiers else { return event }
            let lowered = key.lowercased()
            let wantsOption = flags.contains(.option)
            let wantsShift = flags.contains(.shift)

            let handled: Bool
            if lowered == "l" && wantsShift && !wantsOption {
                self.store.toggleLabs()
                handled = true
            } else if lowered == "n" && !wantsOption && !wantsShift {
                Task { await self.store.createThread() }
                handled = true
            } else if lowered == "i" && !wantsOption && !wantsShift {
                self.store.toggleInspector()
                handled = true
            } else if lowered == "s" && wantsOption && !wantsShift {
                self.store.toggleSidebar()
                handled = true
            } else if !wantsOption && !wantsShift, let number = Int(key), (1...5).contains(number) {
                if let tab = ChatInspectorTab.allCases.first(where: { $0.shortcutNumber == number }) {
                    self.store.selectInspectorTab(tab)
                }
                handled = true
            } else {
                handled = false
            }
            return handled ? nil : event
        }
    }

    // MARK: - NSToolbarDelegate

    public func toolbarDefaultItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        [
            ToolbarIdentifier.sidebar,
            ToolbarIdentifier.newThread,
            .flexibleSpace,
            ToolbarIdentifier.labs,
            ToolbarIdentifier.inspector,
        ]
    }

    public func toolbarAllowedItemIdentifiers(_ toolbar: NSToolbar) -> [NSToolbarItem.Identifier] {
        toolbarDefaultItemIdentifiers(toolbar)
    }

    public func toolbar(
        _ toolbar: NSToolbar,
        itemForItemIdentifier itemIdentifier: NSToolbarItem.Identifier,
        willBeInsertedIntoToolbar flag: Bool
    ) -> NSToolbarItem? {
        let item = NSToolbarItem(itemIdentifier: itemIdentifier)
        switch itemIdentifier {
        case ToolbarIdentifier.sidebar:
            item.label = "Sidebar"
            item.paletteLabel = "Toggle Sidebar"
            item.toolTip = "Toggle Sidebar (⌘⌥S)"
            item.image = NSImage(
                systemSymbolName: "sidebar.left",
                accessibilityDescription: "Toggle Sidebar"
            )
            item.target = self
            item.action = #selector(toggleSidebarAction)
        case ToolbarIdentifier.newThread:
            item.label = "New Chat"
            item.paletteLabel = "New Chat"
            item.toolTip = "New Chat (⌘N)"
            item.image = NSImage(
                systemSymbolName: "square.and.pencil",
                accessibilityDescription: "New Chat"
            )
            item.target = self
            item.action = #selector(newThreadAction)
        case ToolbarIdentifier.labs:
            item.label = "Labs"
            item.paletteLabel = "Toggle Labs"
            item.toolTip = "Explore this chat in Labs (⌘⇧L)"
            item.image = NSImage(
                systemSymbolName: "flask",
                accessibilityDescription: "Toggle Labs"
            )
            item.target = self
            item.action = #selector(toggleLabsAction)
        case ToolbarIdentifier.inspector:
            item.label = "Details"
            item.paletteLabel = "Toggle Details"
            item.toolTip = "Context, thinking, actions and settings for this chat (⌘I)"
            item.image = NSImage(
                systemSymbolName: "sidebar.right",
                accessibilityDescription: "Toggle Details"
            )
            item.target = self
            item.action = #selector(toggleInspectorAction)
        default:
            return nil
        }
        return item
    }

    @objc private func toggleSidebarAction() {
        store.toggleSidebar()
    }

    @objc private func newThreadAction() {
        Task { await store.createThread() }
    }

    @objc private func toggleLabsAction() {
        store.toggleLabs()
    }

    @objc private func toggleInspectorAction() {
        store.toggleInspector()
    }
}
