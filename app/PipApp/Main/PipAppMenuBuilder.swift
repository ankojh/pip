// Pip v2 · Chat·5 standard macOS main menu.
//
// The full Pip / File / Edit / View / Model / Window menu tree for the Agentic
// Chat app. Edit uses the standard responder chain (Undo, Cut, Copy, Paste,
// Select All) so copy/paste works in the composer and transcript; View maps the
// pane shortcuts (⌘⌥S, ⌘I, ⌘1–⌘4, ⌘⇧I, ⌘⇧L); File covers New Chat, workspace
// selection and Markdown export. Nothing here requests a macOS permission.

import AppKit
import PipShell

@MainActor
public final class PipAppMenuBuilder: NSObject {
    /// Install the main menu with the delegate as the action target.
    public static func installMainMenu(target: PipChatAppDelegate) {
        let mainMenu = NSMenu()
        mainMenu.addItem(PipAppMenuBuilder.appMenu(target: target))
        mainMenu.addItem(PipAppMenuBuilder.fileMenu(target: target))
        mainMenu.addItem(PipAppMenuBuilder.editMenu(target: target))
        mainMenu.addItem(PipAppMenuBuilder.viewMenu(target: target))
        mainMenu.addItem(PipAppMenuBuilder.modelMenu(target: target))
        mainMenu.addItem(PipAppMenuBuilder.windowMenu(target: target))
        NSApp.mainMenu = mainMenu
    }

    private static func item(
        title: String,
        action: Selector?,
        key: String,
        modifiers: NSEvent.ModifierFlags = [.command],
        target: AnyObject? = nil
    ) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.keyEquivalentModifierMask = modifiers
        item.target = target
        return item
    }

    // MARK: Pip

    private static func appMenu(target: PipChatAppDelegate) -> NSMenuItem {
        let root = NSMenuItem()
        let menu = NSMenu(title: "Pip")
        menu.addItem(
            withTitle: "About Pip",
            action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)),
            keyEquivalent: ""
        )
        menu.addItem(.separator())
        menu.addItem(item(title: "Settings…", action: #selector(PipChatAppDelegate.openSettings(_:)), key: ",", target: target))
        menu.addItem(.separator())
        // Standard Quit routes through the responder chain to NSApplication.
        menu.addItem(withTitle: "Quit Pip", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        root.submenu = menu
        return root
    }

    // MARK: File

    private static func fileMenu(target: PipChatAppDelegate) -> NSMenuItem {
        let root = NSMenuItem()
        let menu = NSMenu(title: "File")
        menu.addItem(item(title: "New Chat", action: #selector(PipChatAppDelegate.newChat(_:)), key: "n", target: target))
        menu.addItem(item(title: "Open Workspace Folder…", action: #selector(PipChatAppDelegate.openWorkspace(_:)), key: "o", target: target))
        menu.addItem(item(title: "Export Current Chat…", action: #selector(PipChatAppDelegate.exportChat(_:)), key: "e", target: target))
        menu.addItem(.separator())
        // Close Window routes through the responder chain to the key NSWindow.
        menu.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        root.submenu = menu
        return root
    }

    // MARK: Edit

    private static func editMenu(target: PipChatAppDelegate) -> NSMenuItem {
        let root = NSMenuItem()
        let menu = NSMenu(title: "Edit")
        menu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
        menu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
        menu.addItem(.separator())
        menu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        menu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        menu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
        menu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        root.submenu = menu
        return root
    }

    // MARK: View

    private static func viewMenu(target: PipChatAppDelegate) -> NSMenuItem {
        let root = NSMenuItem()
        let menu = NSMenu(title: "View")
        menu.addItem(
            item(
                title: "Toggle Sidebar",
                action: #selector(PipChatAppDelegate.toggleSidebar(_:)),
                key: "s",
                modifiers: [.command, .option],
                target: target
            )
        )
        menu.addItem(
            item(
                title: "Toggle Details",
                action: #selector(PipChatAppDelegate.toggleInspector(_:)),
                key: "i",
                target: target
            )
        )
        menu.addItem(.separator())
        menu.addItem(item(title: "Context", action: #selector(PipChatAppDelegate.openContextPane(_:)), key: "1", target: target))
        menu.addItem(item(title: "Thinking", action: #selector(PipChatAppDelegate.openReasoningPane(_:)), key: "2", target: target))
        menu.addItem(item(title: "Actions", action: #selector(PipChatAppDelegate.openToolsPane(_:)), key: "3", target: target))
        menu.addItem(item(title: "Settings Pane", action: #selector(PipChatAppDelegate.openSettingsPane(_:)), key: "4", target: target))
        menu.addItem(item(title: "Learn", action: #selector(PipChatAppDelegate.openLearnPane(_:)), key: "5", target: target))
        menu.addItem(.separator())
        menu.addItem(
            item(
                title: "Pop Out Details",
                action: #selector(PipChatAppDelegate.popOutInspector(_:)),
                key: "I",
                modifiers: [.command, .shift],
                target: target
            )
        )
        menu.addItem(
            item(
                title: "Toggle Labs",
                action: #selector(PipChatAppDelegate.openDeepWorkbenches(_:)),
                key: "L",
                modifiers: [.command, .shift],
                target: target
            )
        )
        root.submenu = menu
        return root
    }

    // MARK: Model

    private static func modelMenu(target: PipChatAppDelegate) -> NSMenuItem {
        let root = NSMenuItem()
        let menu = NSMenu(title: "Model")
        menu.addItem(item(title: "Refresh Models", action: #selector(PipChatAppDelegate.refreshModels(_:)), key: "r", target: target))
        menu.addItem(item(title: "Restart Chat Engine", action: #selector(PipChatAppDelegate.restartEngine(_:)), key: "", target: target))
        root.submenu = menu
        return root
    }

    // MARK: Window

    private static func windowMenu(target: PipChatAppDelegate) -> NSMenuItem {
        let root = NSMenuItem()
        let menu = NSMenu(title: "Window")
        menu.addItem(
            withTitle: "Minimize",
            action: #selector(NSWindow.performMiniaturize(_:)),
            keyEquivalent: "m"
        )
        menu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        menu.addItem(.separator())
        menu.addItem(
            withTitle: "Bring All to Front",
            action: #selector(NSApplication.arrangeInFront(_:)),
            keyEquivalent: ""
        )
        root.submenu = menu
        NSApp.windowsMenu = menu
        return root
    }
}

// MARK: - Delegate actions

extension PipChatAppDelegate {
    // File

    @objc public func newChat(_ sender: Any?) {
        Task { await store.createThread() }
    }

    @objc public func openWorkspace(_ sender: Any?) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Use Folder"
        panel.message = "Pip's tools are sandboxed to this folder for new messages."
        if panel.runModal() == .OK, let url = panel.url {
            Task { await store.selectWorkspace(url: url) }
        }
    }

    @objc public func exportChat(_ sender: Any?) {
        guard store.selectedThreadId != nil else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(store.selectedThread?.thread.title ?? "chat").md"
        panel.isExtensionHidden = false
        panel.prompt = "Export"
        if panel.runModal() == .OK, let url = panel.url {
            Task {
                if let data = await store.exportSelectedThread(format: "markdown") {
                    try? data.write(to: url)
                }
            }
        }
    }

    // View

    @objc public func openSettings(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.toggleInspector(tab: .settings)
    }

    @objc public func toggleSidebar(_ sender: Any?) {
        store.toggleSidebar()
    }

    @objc public func toggleInspector(_ sender: Any?) {
        store.toggleInspector()
    }

    @objc public func openContextPane(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.selectInspectorTab(.context)
    }

    @objc public func openReasoningPane(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.selectInspectorTab(.reasoning)
    }

    @objc public func openToolsPane(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.selectInspectorTab(.tools)
    }

    @objc public func openSettingsPane(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.selectInspectorTab(.settings)
    }

    @objc public func openLearnPane(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.selectInspectorTab(.learn)
    }

    @objc public func popOutInspector(_ sender: Any?) {
        chatWindowController?.popOutInspector()
    }

    @objc public func openDeepWorkbenches(_ sender: Any?) {
        chatWindowController?.presentChat()
        store.toggleLabs(tab: .llm)
    }

    // Model

    @objc public func refreshModels(_ sender: Any?) {
        Task { await store.refreshModels() }
    }

    @objc public func restartEngine(_ sender: Any?) {
        engineManager.restart()
    }
}
