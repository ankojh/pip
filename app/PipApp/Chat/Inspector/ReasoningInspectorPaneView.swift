// Pip v2 · Chat·4 Reasoning & Trace pane.
//
// Turn selector, per-thread RAG context controls, honest provenance badge,
// metrics strip (every absent value renders "—", never a fabricated number),
// searchable full reasoning trace, and collapsible system-context / raw-JSON
// sections.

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
    @State private var showsSystemContext = false
    @State private var showsRawJSON = false

    init(store: PipChatStore) {
        self.store = store
    }

    private var turns: [ChatTurn] {
        store.selectedThread?.turns ?? []
    }

    private var selectedTurn: ChatTurn? {
        ChatReasoningSelection.resolvedTurn(turns: turns, inspectedId: store.inspectedTurnId)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                ThreadRagContextSection(store: store)

                if turns.isEmpty {
                    emptyNotice
                } else if let turn = selectedTurn {
                    turnSelector(selected: turn)
                    provenanceBadge(turn)
                    metricsStrip(turn)
                    if !turn.ragCitations.isEmpty {
                        ragTurnSummarySection(turn)
                    }
                    traceSection(turn)
                    systemContextSection
                    rawJSONSection(turn)
                }
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    private func ragTurnSummarySection(_ turn: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Retrieved Context")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            HStack(spacing: 8) {
                Text("\(turn.ragCitations.count) chunks")
                    .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if let meta = turn.ragMeta {
                    Text(meta.budgetSummary)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    if let ms = meta.totalTimingMs {
                        Text(ChatTimeFormat.duration(ms: ms))
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                }
                Spacer(minLength: 0)
            }
        }
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.canvas.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }

    private var emptyNotice: some View {
        VStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: "brain.head.profile")
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("No turns yet")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text("Send a message and its reasoning trace will appear here.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, PipSpacing.betweenSections)
    }

    private func turnSelector(selected: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Turn Trace")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Picker(
                "Turn",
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
                ForEach(turns) { turn in
                    Text("\(turn.sequence + 1) · \(turn.isUser ? "You" : "Pip")")
                        .tag(turn.id)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .accessibilityLabel("Turn selector")
            .id(store.selectedThreadId)
        }
    }

    private func provenanceBadge(_ turn: ChatTurn) -> some View {
        HStack(spacing: 6) {
            Image(systemName: provenanceIcon(turn.provenanceValue))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text(turn.provenanceValue.title)
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            if turn.provenanceValue == .unavailable && !turn.isUser {
                Text("model did not expose thinking")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Reasoning provenance: \(turn.provenanceValue.title)")
    }

    private func provenanceIcon(_ provenance: ChatReasoningProvenance) -> String {
        switch provenance {
        case .native: return "checkmark.seal.fill"
        case .tagParsed: return "chevron.left.forwardslash.chevron.right"
        case .unavailable: return "minus.circle"
        }
    }

    private func metricsStrip(_ turn: ChatTurn) -> some View {
        let columns = [
            GridItem(.flexible(), spacing: PipSpacing.withinGroup),
            GridItem(.flexible(), spacing: PipSpacing.withinGroup),
        ]
        return LazyVGrid(columns: columns, alignment: .leading, spacing: PipSpacing.withinGroup) {
            metricCell("TTFT", ChatTimeFormat.duration(ms: turn.ttftMs))
            metricCell("Total", ChatTimeFormat.duration(ms: turn.totalMs))
            metricCell("Prompt Tokens", ChatMetricsFormatting.tokenCount(turn.promptTokens))
            metricCell("Thinking Tokens", ChatMetricsFormatting.tokenCount(turn.thinkingTokens))
            metricCell("Completion Tokens", ChatMetricsFormatting.tokenCount(turn.completionTokens))
            metricCell(
                "Tokens/sec",
                ChatMetricsFormatting.tokensPerSecond(
                    completionTokens: turn.completionTokens,
                    totalMs: turn.totalMs
                )
            )
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Turn metrics")
    }

    private func metricCell(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(value)
                .font(PipTypeRole.monospaced.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
        }
        .padding(PipSpacing.withinGroup)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.canvas.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }

    private func traceSection(_ turn: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack {
                Text("Reasoning Trace")
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                if !turn.reasoningText.isEmpty {
                    Button {
                        let pasteboard = NSPasteboard.general
                        pasteboard.clearContents()
                        pasteboard.setString(turn.reasoningText, forType: .string)
                    } label: {
                        Label("Copy", systemImage: "doc.on.doc")
                            .labelStyle(.iconOnly)
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityLabel("Copy reasoning trace")
                }
            }
            if !searchText.isEmpty {
                HStack(spacing: PipSpacing.withinGroup) {
                    Image(systemName: "magnifyingglass")
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    TextField("Search trace", text: $searchText)
                        .textFieldStyle(.plain)
                        .font(PipTypeRole.metadata.font(in: theme))
                }
                .padding(PipSpacing.withinGroup)
                .background(theme.palette.canvas.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
            }
            if turn.isUser {
                Text("User turns carry no reasoning trace.")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else if turn.reasoningText.isEmpty {
                Text("No thinking text was exposed for this turn.")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                Text(filteredTrace(turn.reasoningText))
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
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

    private var systemContextSection: some View {
        DisclosureGroup(isExpanded: $showsSystemContext) {
            VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                Text("System Prompt")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Text(systemPromptText)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(.top, PipSpacing.withinGroup)
        } label: {
            Text("Prompt / System Context & Config Snapshot")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private var systemPromptText: String {
        let prompt = store.runtimeConfig?.systemPrompt
            ?? store.selectedThread?.thread.systemPrompt
            ?? ""
        if prompt.isEmpty { return "(no system prompt configured)" }
        return prompt
    }

    private func rawJSONSection(_ turn: ChatTurn) -> some View {
        DisclosureGroup(isExpanded: $showsRawJSON) {
            Text(Self.prettyJSON(turn))
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .padding(.top, PipSpacing.withinGroup)
        } label: {
            Text("Raw Turn JSON")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private static func prettyJSON(_ turn: ChatTurn) -> String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(turn),
              let text = String(data: data, encoding: .utf8) else {
            return "(could not serialize turn)"
        }
        return text
    }
}
