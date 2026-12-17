// Pip · message composer.
//
// One calm well: multi-line input with a placeholder (Return sends,
// Shift+Return inserts a newline), then a quiet footer — the "Think" menu
// (remembered per chat), the folder Pip can look at, a live context meter
// that opens Details → Context, and Send/Stop.

import SwiftUI

/// Grows the editor with its text instead of reserving the maximum height.
/// Pure and unit-tested in `PipChatContextTests`.
public enum ChatComposerSizing {
    public static func editorHeight(for text: String, compact: Bool) -> CGFloat {
        let charsPerLine = compact ? 38 : 84
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false).reduce(0) { total, line in
            total + max(1, Int((Double(line.count) / Double(charsPerLine)).rounded(.up)))
        }
        let lineHeight: CGFloat = 20
        let minimum: CGFloat = compact ? 30 : 34
        let maximum: CGFloat = compact ? 110 : 156
        return min(maximum, max(minimum, CGFloat(max(1, lines)) * lineHeight + 6))
    }
}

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
                ZStack(alignment: .topLeading) {
                    if store.composerDraft.isEmpty {
                        Text(isCompact ? "Message Pip…" : "Message Pip…  (⇧↵ for a new line)")
                            .font(PipTypeRole.body.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor.opacity(0.8))
                            .padding(.leading, 5)
                            .padding(.top, 1)
                            .allowsHitTesting(false)
                            .accessibilityHidden(true)
                    }
                TextEditor(text: $store.composerDraft)
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .scrollContentBackground(.hidden)
                    .frame(height: ChatComposerSizing.editorHeight(for: store.composerDraft, compact: isCompact))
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
                }

                HStack(spacing: 10) {
                    thinkMenu
                    if !isCompact {
                        workspaceMeta
                    }
                    Spacer(minLength: 0)
                    if store.isStreaming {
                        Text(isCompact ? "Answering…" : "Pip is answering…")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                            .lineLimit(1)
                    } else if store.selectedThreadId != nil {
                        contextMeter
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
        .help(
            store.workspacePath.isEmpty
                ? "No folder chosen — pick one in the sidebar"
                : "Pip can look at files in \(store.workspacePath)"
        )
        .accessibilityLabel("Folder: \(workspaceName)")
    }

    private var thinkMenu: some View {
        Menu {
            Picker(
                "Think before answering",
                selection: Binding(
                    get: { store.reasoningEffort },
                    set: { effort in Task { await store.setReasoningEffort(effort) } }
                )
            ) {
                ForEach(ChatReasoningEffort.allCases) { effort in
                    Text("\(ChatPlainLanguage.thinkTitle(effort)) — \(ChatPlainLanguage.thinkExplanation(effort))")
                        .tag(effort)
                }
            }
            .pickerStyle(.inline)
        } label: {
            HStack(spacing: 4) {
                Image(systemName: store.reasoningEffort == .off ? "lightbulb" : "lightbulb.fill")
                    .font(.system(size: 10))
                    .accessibilityHidden(true)
                Text(
                    store.reasoningEffort == .off
                        ? "Think"
                        : "Think: \(ChatPlainLanguage.thinkTitle(store.reasoningEffort))"
                )
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .lineLimit(1)
            }
            .foregroundStyle(
                store.reasoningEffort == .off
                    ? theme.palette.muted.swiftUIColor
                    : theme.palette.accent.swiftUIColor
            )
        }
        .menuStyle(.borderlessButton)
        .menuIndicator(.hidden)
        .fixedSize()
        .help("How hard Pip thinks before answering (remembered for this chat)")
        .accessibilityLabel("Think before answering: \(ChatPlainLanguage.thinkTitle(store.reasoningEffort))")
    }

    private var contextMeter: some View {
        let budget = store.contextBudget
        return Button {
            store.selectInspectorTab(.context)
        } label: {
            HStack(spacing: 5) {
                ChatContextGauge(fraction: budget.fraction, height: 4)
                    .frame(width: 28)
                Text(budget.shortLabel)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(
                        budget.isNearlyFull
                            ? theme.palette.warning.swiftUIColor
                            : theme.palette.muted.swiftUIColor
                    )
                    .monospacedDigit()
            }
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help(contextHelp(budget))
        .accessibilityLabel("Context: \(budget.shortLabel). Show what Pip sees.")
    }

    private func contextHelp(_ budget: ChatContextBudget) -> String {
        let used = ChatPlainLanguage.approxTokens(budget.estimatedTokens)
        if let window = budget.windowTokens {
            return "What Pip sees next: \(used) of \(window.formatted()) tokens. Click for the breakdown."
        }
        return "What Pip sees next: \(used) tokens. Click for the breakdown."
    }

    private var workspaceName: String {
        guard !store.workspacePath.isEmpty else { return "No folder" }
        return (store.workspacePath as NSString).lastPathComponent
    }
}
