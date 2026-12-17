// Pip v2 · Chat·3 conversation sidebar.
//
// New chat, search, thread rows with rename/delete actions, the workspace
// folder picker and the engine connection footer. NSOpenPanel is the only
// AppKit surface here and grants no system permission.

import AppKit
import SwiftUI

struct ChatSidebarView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let onRestartEngine: (() -> Void)?

    @State private var renamingThread: ChatThread?
    @State private var renameText = ""

    init(store: PipChatStore, onRestartEngine: (() -> Void)?) {
        self.store = store
        self.onRestartEngine = onRestartEngine
    }

    var body: some View {
        VStack(spacing: 0) {
            VStack(spacing: 10) {
                header
                searchField
            }
            .padding(.horizontal, PipSpacing.drawerHorizontal)
            .padding(.top, 12)
            .padding(.bottom, 10)

            threadList
                .padding(.horizontal, 10)

            PipHairline(.horizontal)

            VStack(alignment: .leading, spacing: 10) {
                workspaceBox
                engineFooter
            }
            .padding(.horizontal, PipSpacing.drawerHorizontal)
            .padding(.vertical, 12)
        }
        .frame(maxHeight: .infinity, alignment: .top)
        .background(theme.palette.panel.swiftUIColor)
        .sheet(item: $renamingThread) { thread in
            renameSheet(for: thread)
        }
    }

    // MARK: Header

    private var header: some View {
        HStack {
            Text("Chats")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .textCase(.uppercase)
            Spacer()
            Button {
                Task { await store.createThread() }
            } label: {
                Label("New Chat", systemImage: "plus")
                    .labelStyle(.iconOnly)
                    .font(.system(size: 12, weight: .medium))
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("New Chat (⌘N)")
            .accessibilityLabel("New Chat")
        }
    }

    private var searchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .font(.system(size: 11))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            TextField("Search threads", text: $store.searchQuery)
                .textFieldStyle(.plain)
                .font(PipTypeRole.metadata.font(in: theme))
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(theme.palette.canvas.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Search threads")
    }

    // MARK: Thread list

    private var threadList: some View {
        ScrollView {
            LazyVStack(spacing: 2) {
                if store.visibleThreads.isEmpty {
                    Text(
                        store.searchQuery.isEmpty
                            ? "No conversations yet. Start a new chat."
                            : "No threads match “\(store.searchQuery)”."
                    )
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(PipSpacing.withinGroup)
                }
                ForEach(store.visibleThreads) { thread in
                    threadRow(thread)
                }
            }
        }
        .frame(maxHeight: .infinity)
        .accessibilityLabel("Threads")
    }

    private func threadRow(_ thread: ChatThread) -> some View {
        let isSelected = store.selectedThreadId == thread.id
        let isActive = store.activeThreadId == thread.id && store.isStreaming
        return Button {
            Task { await store.selectThread(thread.id) }
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    if isActive {
                        Circle()
                            .fill(theme.palette.accent.swiftUIColor)
                            .frame(width: 6, height: 6)
                            .accessibilityHidden(true)
                    }
                    Text(thread.title.isEmpty ? "Untitled" : thread.title)
                        .font(PipTypeRole.metadata.font(in: theme, weight: isSelected ? .semibold : .regular))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .lineLimit(1)
                    Spacer(minLength: 0)
                }
                HStack(spacing: 6) {
                    if !thread.modelId.isEmpty {
                        Text(thread.modelId)
                            .lineLimit(1)
                    }
                    Text("·")
                    Text(
                        thread.turnCount == 0
                            ? ChatTimeFormat.relativeLabel(
                                nowMs: Int(Date().timeIntervalSince1970 * 1_000),
                                createdAtMs: thread.updatedAtMs
                            )
                            : "\(thread.turnCount) turns · \(thread.toolCallCount) tools"
                    )
                    .lineLimit(1)
                }
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .padding(.horizontal, PipSpacing.withinGroup)
            .padding(.vertical, PipSpacing.withinGroup - 1)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .fill(
                        isSelected
                            ? theme.palette.canvas.swiftUIColor
                            : Color.clear
                    )
            )
            .contentShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        }
        .buttonStyle(.plain)
        .contextMenu {
            Button("Rename…") {
                renameText = thread.title
                renamingThread = thread
            }
            Button("Delete", role: .destructive) {
                Task { await store.deleteThread(thread.id) }
            }
        }
        .accessibilityLabel(
            "\(thread.title), \(thread.turnCount) turns, \(thread.modelId)"
        )
    }

    // MARK: Workspace

    private var workspaceBox: some View {
        HStack(spacing: 6) {
            Image(systemName: "folder")
                .font(.system(size: 11))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text(workspaceDisplayName)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .lineLimit(1)
                .help(store.workspacePath.isEmpty ? "Workspace Scope" : "Workspace Scope: \(store.workspacePath)")
            Spacer(minLength: 0)
            Button("Choose…") {
                chooseWorkspace()
            }
            .buttonStyle(.borderless)
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .accessibilityLabel("Choose Workspace Folder")
        }
    }

    private var workspaceDisplayName: String {
        if store.workspacePath.isEmpty { return "No folder selected" }
        return (store.workspacePath as NSString).lastPathComponent
    }

    private func chooseWorkspace() {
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

    // MARK: Engine footer

    private var engineFooter: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Circle()
                    .fill(connectionColor)
                    .frame(width: 7, height: 7)
                    .accessibilityHidden(true)
                Text(store.connectionState.label)
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .lineLimit(1)
                Text("·")
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityHidden(true)
                providerBadge
                Spacer(minLength: 0)
                if let onRestartEngine {
                    Button("Restart") {
                        onRestartEngine()
                    }
                    .buttonStyle(.borderless)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityLabel("Restart Chat Engine")
                }
            }
            if store.selectedModel.isEmpty {
                Button {
                    Task {
                        await store.refreshModels()
                        if store.selectedModel.isEmpty {
                            store.selectInspectorTab(.settings)
                        }
                    }
                } label: {
                    Text("No model selected — choose…")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                        .lineLimit(1)
                }
                .buttonStyle(.plain)
                .help("Discover local models or open Model & Settings (⌘3)")
                .accessibilityLabel("Select Model")
            } else {
                Text(modelLabel)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .lineLimit(1)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Engine: \(store.connectionState.label), model \(modelLabel)")
    }

    private var connectionColor: Color {
        switch store.connectionState {
        case .connected: return theme.palette.success.swiftUIColor
        case .failed: return theme.palette.danger.swiftUIColor
        case .connecting: return theme.palette.warning.swiftUIColor
        case .idle: return theme.palette.muted.swiftUIColor
        }
    }

    private var modelLabel: String {
        if store.selectedModel.isEmpty { return "no model selected" }
        return store.selectedModel
    }

    private var providerBadge: some View {
        let remote = store.runtimeConfig?.allowRemote == true
        let label = remote ? "Remote" : "Local"
        return Text(label)
            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
            .foregroundStyle(remote ? theme.palette.warning.swiftUIColor : theme.palette.success.swiftUIColor)
    }

    // MARK: Rename sheet

    private func renameSheet(for thread: ChatThread) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            Text("Rename chat")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            TextField("Title", text: $renameText)
                .textFieldStyle(.roundedBorder)
                .font(PipTypeRole.body.font(in: theme))
            HStack {
                Spacer()
                Button("Cancel") {
                    renamingThread = nil
                }
                .keyboardShortcut(.cancelAction)
                Button("Rename") {
                    let title = renameText.trimmingCharacters(in: .whitespacesAndNewlines)
                    let threadId = thread.id
                    renamingThread = nil
                    if !title.isEmpty {
                        Task { await store.renameThread(threadId, title: title) }
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(renameText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(PipSpacing.betweenControls)
        .frame(width: 340)
    }
}
