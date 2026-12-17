// Pip v2 · Chat·3 message composer.
//
// Unified quiet composer well: multi-line input (Return sends, Shift+Return
// inserts a newline) with integrated workspace, reasoning-effort metadata and
// Send/Stop inside one calm frame.

import SwiftUI

struct ChatComposerView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let isCompact: Bool
    @FocusState private var isFocused: Bool

    init(store: PipChatStore, isCompact: Bool = false) {
        self.store = store
        self.isCompact = isCompact
    }

    var body: some View {
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 6) {
                TextEditor(text: $store.composerDraft)
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .scrollContentBackground(.hidden)
                    .frame(minHeight: isCompact ? 34 : 40, maxHeight: isCompact ? 110 : 156)
                    .focused($isFocused)
                    .onKeyPress(phases: .down) { press in
                        guard press.key == .return else { return .ignored }
                        if press.modifiers.contains(.shift) {
                            return .ignored
                        }
                        send()
                        return .handled
                    }
                    .accessibilityLabel("Message Pip")

                HStack(spacing: 8) {
                    workspaceMeta
                    Text("·")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    effortMeta
                    Spacer(minLength: 0)
                    if !isCompact || store.isStreaming {
                        Text(
                            store.isStreaming
                                ? (isCompact ? "Responding…" : "Pip is responding…")
                                : "↵ send · ⇧↵ newline"
                        )
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(1)
                    }
                    sendStopButton
                }
            }
            .padding(.horizontal, isCompact ? 10 : 12)
            .padding(.top, 8)
            .padding(.bottom, 8)
            .background(
                isCompact
                    ? theme.palette.canvas.swiftUIColor
                    : theme.palette.panel.swiftUIColor
            )
            .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                    .stroke(
                        isFocused
                            ? theme.palette.accent.swiftUIColor
                            : theme.palette.hairline.swiftUIColor,
                        lineWidth: isFocused ? 1.5 : 1
                    )
            )
            .frame(maxWidth: isCompact ? .infinity : 740)
        }
        .frame(maxWidth: .infinity)
        .padding(.horizontal, isCompact ? 12 : PipSpacing.betweenControls)
        .padding(.top, 4)
        .padding(.bottom, isCompact ? 12 : 14)
        .background(
            isCompact
                ? theme.palette.panel.swiftUIColor
                : theme.palette.canvas.swiftUIColor
        )
    }

    private func send() {
        guard !store.isStreaming else { return }
        let content = store.composerDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty else { return }
        Task { await store.sendFromComposer() }
    }

    private var sendStopButton: some View {
        Button {
            if store.isStreaming {
                Task { await store.stopGeneration() }
            } else {
                send()
            }
        } label: {
            Image(systemName: store.isStreaming ? "stop.fill" : "arrow.up")
                .font(.system(size: 12, weight: .semibold))
                .frame(width: 28, height: 28)
                .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                .background(theme.palette.accent.swiftUIColor)
                .clipShape(Circle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(store.isStreaming ? "Stop generation" : "Send message")
        .disabled(
            !store.isStreaming
                && store.composerDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        )
    }

    private var workspaceMeta: some View {
        HStack(spacing: 4) {
            Image(systemName: "folder")
                .font(.system(size: 10))
                .accessibilityHidden(true)
            Text(workspaceName)
                .lineLimit(1)
        }
        .font(PipTypeRole.caption.font(in: theme))
        .foregroundStyle(theme.palette.muted.swiftUIColor)
        .help(store.workspacePath.isEmpty ? "No workspace selected" : store.workspacePath)
        .accessibilityLabel("Workspace: \(workspaceName)")
    }

    private var effortMeta: some View {
        Text(isCompact ? store.reasoningEffort.title : "Reasoning: \(store.reasoningEffort.title)")
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .lineLimit(1)
    }

    private var workspaceName: String {
        guard !store.workspacePath.isEmpty else { return "No workspace" }
        return (store.workspacePath as NSString).lastPathComponent
    }
}
