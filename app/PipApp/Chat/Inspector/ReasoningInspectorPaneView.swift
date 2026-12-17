// Pip · Details → Thinking: how one reply came about.
//
// Reply picker, a plain-language note on where the thinking came from (honest
// provenance), timing and size facts (every absent value renders "—", never a
// fabricated number), the full searchable thinking text, and a "Technical
// details" fold with the instructions, settings snapshot and raw turn JSON.

import AppKit
import SwiftUI

// MARK: - Pure helpers (unit-tested)

/// Metrics presentation: absent values are "—", never invented.
public enum ChatMetricsFormatting {
    public static func tokensPerSecond(completionTokens: Int?, totalMs: Double?) -> String {
        guard let tokens = completionTokens, let ms = totalMs, ms > 0 else { return "—" }
        return String(format: "%.1f", Double(tokens) / (ms / 1_000))
    }

    public static func tokenCount(_ count: Int?) -> String {
        guard let count else { return "—" }
        return "\(count)"
    }
}

/// Which turn the Reasoning pane shows: the inspected turn if it exists,
/// otherwise the most recent assistant turn, otherwise the last turn.
public enum ChatReasoningSelection {
    public static func resolvedTurn(turns: [ChatTurn], inspectedId: String?) -> ChatTurn? {
        if let inspectedId, let turn = turns.first(where: { $0.id == inspectedId }) {
            return turn
        }
        return turns.last(where: { !$0.isUser }) ?? turns.last
    }
}

// MARK: - View

struct ReasoningInspectorPaneView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    @State private var searchText = ""

    init(store: PipChatStore) {
        self.store = store
    }

    private var turns: [ChatTurn] {
        store.selectedThread?.turns ?? []
    }

    private var replies: [ChatTurn] {
        turns.filter { !$0.isUser }
    }

    private var selectedTurn: ChatTurn? {
        ChatReasoningSelection.resolvedTurn(turns: turns, inspectedId: store.inspectedTurnId)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                if replies.isEmpty {
                    emptyNotice
                } else if let turn = selectedTurn {
                    replyPicker(selected: turn)
                    if turn.isUser {
                        Text("That's your message. Pick one of Pip's replies above to see how it answered.")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    } else {
                        factsCard(turn)
                        traceSection(turn)
                        if !turn.ragCitations.isEmpty {
                            documentsCard(turn)
                        }
                        technicalDetails(turn)
                    }
                }
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    private var emptyNotice: some View {
        VStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: "lightbulb")
                .font(.system(size: 22))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("No replies yet")
                .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text("Send a message and you'll see how Pip worked out its answer.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, PipSpacing.betweenSections)
    }

    private func replyPicker(selected: ChatTurn) -> some View {
        HStack(spacing: 8) {
            Text("Reply")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Picker(
                "Reply",
                selection: Binding(
                    get: { selected.id },
                    set: { newValue in
                        guard store.inspectedTurnId != newValue else { return }
                        Task { @MainActor in
                            store.inspectedTurnId = newValue
                        }
                    }
                )
            ) {
                if selected.isUser {
                    Text("Your message").tag(selected.id)
                }
                ForEach(Array(replies.enumerated()), id: \.element.id) { index, turn in
                    Text(Self.replyLabel(index: index, turn: turn)).tag(turn.id)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .accessibilityLabel("Choose a reply")
            .id(store.selectedThreadId)
        }
    }

    static func replyLabel(index: Int, turn: ChatTurn) -> String {
        let text = turn.content.split(whereSeparator: \.isNewline).first.map(String.init) ?? ""
        let snippet = text.count > 40 ? String(text.prefix(39)) + "…" : text
        return snippet.isEmpty ? "#\(index + 1)" : "#\(index + 1) · \(snippet)"
    }

    private func factsCard(_ turn: ChatTurn) -> some View {
        ChatCard {
            HStack(spacing: 6) {
                Image(systemName: provenanceIcon(turn.provenanceValue))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityHidden(true)
                Text(ChatPlainLanguage.provenanceExplanation(turn.provenanceValue))
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .help(turn.provenanceValue.title)
            .accessibilityElement(children: .combine)

            let columns = [
                GridItem(.flexible(), spacing: PipSpacing.withinGroup),
                GridItem(.flexible(), spacing: PipSpacing.withinGroup),
            ]
            LazyVGrid(columns: columns, alignment: .leading, spacing: 10) {
                fact("Started answering after", ChatTimeFormat.duration(ms: turn.ttftMs))
                fact("Finished in", ChatTimeFormat.duration(ms: turn.totalMs))
                fact("What it read", ChatMetricsFormatting.tokenCount(turn.promptTokens), unit: "tokens")
                fact("Thinking", ChatMetricsFormatting.tokenCount(turn.thinkingTokens), unit: "tokens")
                fact("Answer", ChatMetricsFormatting.tokenCount(turn.completionTokens), unit: "tokens")
                fact(
                    "Speed",
                    ChatMetricsFormatting.tokensPerSecond(
                        completionTokens: turn.completionTokens,
                        totalMs: turn.totalMs
                    ),
                    unit: "tokens/s"
                )
            }
            .accessibilityElement(children: .contain)
            .accessibilityLabel("Reply facts")

            if !turn.toolCalls.isEmpty {
                Button {
                    if let first = turn.toolCalls.first {
                        store.inspectToolCall(first.callId)
                    }
                } label: {
                    Text("Took \(turn.toolCalls.count) action\(turn.toolCalls.count == 1 ? "" : "s") — see Actions")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                }
                .buttonStyle(.plain)
            }
        }
    }

    private func fact(_ label: String, _ value: String, unit: String? = nil) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            HStack(alignment: .firstTextBaseline, spacing: 3) {
                Text(value)
                    .font(PipTypeRole.monospaced.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if let unit, value != "—" {
                    Text(unit)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    private func provenanceIcon(_ provenance: ChatReasoningProvenance) -> String {
        switch provenance {
        case .native: return "checkmark.seal"
        case .tagParsed: return "text.magnifyingglass"
        case .unavailable: return "eye.slash"
        }
    }

    private func traceSection(_ turn: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            ChatSectionHeader(
                title: "Its thinking",
                trailing: turn.reasoningText.isEmpty ? nil : AnyView(
                    Button {
                        let pasteboard = NSPasteboard.general
                        pasteboard.clearContents()
                        pasteboard.setString(turn.reasoningText, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .help("Copy")
                    .accessibilityLabel("Copy thinking")
                )
            )
            if turn.reasoningText.isEmpty {
                Text("Nothing to show for this reply.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                HStack(spacing: PipSpacing.withinGroup) {
                    Image(systemName: "magnifyingglass")
                        .font(.system(size: 11))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    TextField("Find in thinking", text: $searchText)
                        .textFieldStyle(.plain)
                        .font(PipTypeRole.metadata.font(in: theme))
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 6)
                .background(theme.palette.canvas.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))

                Text(filteredTrace(turn.reasoningText))
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .lineSpacing(3)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func filteredTrace(_ trace: String) -> String {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return trace }
        let matching = trace.components(separatedBy: "\n").filter {
            $0.localizedCaseInsensitiveContains(query)
        }
        return matching.isEmpty ? "(no lines match “\(query)”)" : matching.joined(separator: "\n")
    }

    private func documentsCard(_ turn: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            ChatSectionHeader(
                title: "Looked up in your documents",
                subtitle: "\(turn.ragCitations.count) passage\(turn.ragCitations.count == 1 ? "" : "s") added before answering"
                    + (turn.ragMeta.map { " · \($0.budgetSummary)" } ?? "")
            )
        }
    }

    private func technicalDetails(_ turn: ChatTurn) -> some View {
        ChatTechnicalFold(title: "Technical details") {
            labeled("Instructions used", systemPromptText)
            if !turn.configSnapshot.isEmpty {
                labeled("Settings for this reply", Self.prettyJSON(turn.configSnapshot), mono: true)
            }
            labeled("Raw reply record", Self.prettyJSON(turn), mono: true)
        }
    }

    private func labeled(_ label: String, _ text: String, mono: Bool = false) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(text)
                .font((mono ? PipTypeRole.monospaced : PipTypeRole.caption).font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var systemPromptText: String {
        let prompt = store.selectedThread?.thread.systemPrompt.nonEmpty
            ?? store.runtimeConfig?.systemPrompt
            ?? ""
        if prompt.isEmpty { return "(none)" }
        return prompt
    }

    private static func prettyJSON<T: Encodable>(_ value: T) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(value),
              let text = String(data: data, encoding: .utf8) else {
            return "(could not serialize)"
        }
        return text
    }
}

private extension String {
    var nonEmpty: String? { isEmpty ? nil : self }
}
