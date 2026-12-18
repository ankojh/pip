// Pip · Details → Learn: "how this reply happened", step by step.
//
// A numbered timeline built by `ChatTurnWalkthrough` from the selected reply's
// recorded facts, with "Try it" actions on each step. An experiment re-sends
// the same message in a separate chat with one change
// (`PipChatStore.runExperiment`); inside that experiment chat this pane opens
// with a before/after comparison against the original reply.

import SwiftUI

struct LearnInspectorPaneView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let openWorkbench: ((L4WorkbenchTab) -> Void)?
    @State private var instructionsDraft = ""
    @State private var editingInstructions = false

    init(store: PipChatStore, openWorkbench: ((L4WorkbenchTab) -> Void)? = nil) {
        self.store = store
        self.openWorkbench = openWorkbench
    }

    private var turns: [ChatTurn] { store.selectedThread?.turns ?? [] }
    private var replies: [ChatTurn] { turns.filter { !$0.isUser } }

    private var reply: ChatTurn? {
        if let id = store.inspectedTurnId, let turn = turns.first(where: { $0.id == id && !$0.isUser }) {
            return turn
        }
        return replies.last
    }

    private var userMessage: ChatTurn? {
        guard let reply, let index = turns.firstIndex(where: { $0.id == reply.id }) else { return nil }
        return turns[..<index].last(where: { $0.isUser })
    }

    private var experiment: ChatExperiment? {
        guard let id = store.selectedThreadId else { return nil }
        return store.experiments[id]
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                if let experiment {
                    ExperimentCompareCard(store: store, experiment: experiment)
                }
                if let reply {
                    header(reply)
                    timeline(reply)
                } else if experiment == nil {
                    emptyState
                }
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    // MARK: Header

    private func header(_ reply: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ChatSectionHeader(
                title: "How this reply happened",
                subtitle: "Everything below comes from what Pip recorded for this reply. Use “Try it” to change one thing and see what happens — your chat stays as it is."
            )
            if replies.count > 1 {
                Picker(
                    "Reply",
                    selection: Binding(
                        get: { reply.id },
                        set: { id in Task { @MainActor in store.inspectedTurnId = id } }
                    )
                ) {
                    ForEach(Array(replies.enumerated()), id: \.element.id) { index, turn in
                        Text(ReasoningInspectorPaneView.replyLabel(index: index, turn: turn)).tag(turn.id)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .accessibilityLabel("Choose a reply")
            }
        }
    }

    // MARK: Timeline

    private func timeline(_ reply: ChatTurn) -> some View {
        let steps = ChatTurnWalkthrough.steps(user: userMessage, reply: reply)
        return VStack(alignment: .leading, spacing: 0) {
            ForEach(Array(steps.enumerated()), id: \.element.id) { index, step in
                stepRow(step, number: index + 1, isLast: index == steps.count - 1, reply: reply)
            }
        }
    }

    private func stepRow(_ step: ChatWalkthroughStep, number: Int, isLast: Bool, reply: ChatTurn) -> some View {
        HStack(alignment: .top, spacing: 10) {
            VStack(spacing: 0) {
                Text("\(number)")
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                    .frame(width: 22, height: 22)
                    .background(Circle().fill(theme.palette.accent.swiftUIColor))
                    .accessibilityHidden(true)
                if !isLast {
                    Rectangle()
                        .fill(theme.palette.hairline.swiftUIColor)
                        .frame(width: 2)
                        .frame(maxHeight: .infinity)
                }
            }
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Image(systemName: step.symbol)
                        .font(.system(size: 11))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    Text(step.title)
                        .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                }
                Text(step.body)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                Text(step.technical)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                if !step.tries.isEmpty {
                    tryRow(step.tries, reply: reply)
                }
                if step.tries.contains(.instructionsExperiment) && editingInstructions {
                    instructionsEditor(reply)
                }
            }
            .padding(.bottom, isLast ? 0 : 16)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Step \(number): \(step.title)")
    }

    // MARK: Try it

    private var experimentsBlocked: Bool {
        store.isStreaming || store.isStartingExperiment || store.connectionState != .connected
    }

    private func tryRow(_ tries: [ChatWalkthroughTry], reply: ChatTurn) -> some View {
        FlowRow(spacing: 6, lineSpacing: 6) {
            Text("Try it:")
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .padding(.vertical, 3)
            ForEach(tries) { item in
                tryControl(item, reply: reply)
            }
        }
        .padding(.top, 2)
    }

    @ViewBuilder
    private func tryControl(_ item: ChatWalkthroughTry, reply: ChatTurn) -> some View {
        switch item {
        case .experiment(let change):
            chip(change.tryTitle, symbol: "flask", isExperiment: true) {
                Task { await store.runExperiment(replyTurnId: reply.id, change: change) }
            }
            .disabled(experimentsBlocked)
            .help(change.whatToNotice)
        case .instructionsExperiment:
            chip("Re-run with other instructions…", symbol: "flask", isExperiment: true) {
                if !editingInstructions {
                    instructionsDraft = store.selectedThread?.thread.systemPrompt ?? ""
                }
                editingInstructions.toggle()
            }
            .disabled(experimentsBlocked)
        case .modelExperiment:
            let current = ChatTurnSettings(turn: reply).model
            let others = store.availableModels.filter { $0 != current }
            Menu {
                if others.isEmpty {
                    Text("No other models found")
                }
                ForEach(others, id: \.self) { model in
                    Button(model) {
                        Task { await store.runExperiment(replyTurnId: reply.id, change: .model(model)) }
                    }
                }
            } label: {
                Label("Re-run with another model", systemImage: "flask")
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
            }
            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
            .controlSize(.small)
            .menuStyle(.borderlessButton)
            .fixedSize()
            .padding(.horizontal, 8)
            .padding(.vertical, 3)
            .background(Capsule().fill(theme.palette.accent.swiftUIColor.opacity(0.1)))
            .disabled(experimentsBlocked || others.isEmpty)
            .help("Same message, different model — compare knowledge, tone and speed.")
        case .openContext:
            chip("See what Pip sends now", symbol: "text.below.photo") {
                store.selectInspectorTab(.context)
            }
        case .openActions:
            chip("See each action", symbol: "hammer") {
                if let first = reply.toolCalls.first {
                    store.inspectToolCall(first.callId)
                } else {
                    store.selectInspectorTab(.tools)
                }
            }
        case .openDecoderLab:
            chip("Watch how words are picked (Labs)", symbol: "arrow.up.right.square") {
                if let openWorkbench { openWorkbench(.llm) } else { store.openLabs(.llm) }
            }
            .help("Labs → Model → Decoder & KV shows the candidate words at each step.")
        case .lookInside:
            chip("Look inside the model (Labs)", symbol: "arrow.up.right.square") {
                store.inspectInInternals(turnId: reply.id)
            }
            .help("Opens this reply's message in Labs → Model → Internals.")
        }
    }

    private func chip(
        _ title: String,
        symbol: String,
        isExperiment: Bool = false,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Label(title, systemImage: symbol)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(
                    isExperiment ? theme.palette.accent.swiftUIColor : theme.palette.ink.swiftUIColor
                )
                .padding(.horizontal, 8)
                .padding(.vertical, 3)
                .background(
                    Capsule().fill(
                        isExperiment
                            ? theme.palette.accent.swiftUIColor.opacity(0.1)
                            : theme.palette.canvas.swiftUIColor
                    )
                )
                .overlay(Capsule().stroke(theme.palette.hairline.swiftUIColor, lineWidth: isExperiment ? 0 : 1))
        }
        .buttonStyle(.plain)
    }

    private func instructionsEditor(_ reply: ChatTurn) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Write instructions for the experiment, e.g. “Answer in one sentence” or “Explain it to a 10-year-old”.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            TextEditor(text: $instructionsDraft)
                .font(PipTypeRole.metadata.font(in: theme))
                .scrollContentBackground(.hidden)
                .padding(6)
                .frame(minHeight: 56, maxHeight: 120)
                .background(theme.palette.canvas.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
                .accessibilityLabel("Instructions for the experiment")
            HStack {
                Button("Run experiment") {
                    let text = instructionsDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                    editingInstructions = false
                    Task { await store.runExperiment(replyTurnId: reply.id, change: .instructions(text)) }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(experimentsBlocked)
                Button("Cancel") { editingInstructions = false }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
            }
        }
        .padding(.top, 4)
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: "graduationcap")
                .font(.system(size: 22))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("Send a message, then come back here")
                .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text("You'll see, step by step, what happened to it — and you can re-run it with one thing changed to see the difference.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, PipSpacing.betweenSections)
    }
}

// MARK: - Before / after

/// Pure comparison rows for an experiment (unit-tested).
public enum ChatExperimentComparison {
    public struct Row: Equatable, Identifiable, Sendable {
        public let label: String
        public let before: String
        public let after: String
        public var id: String { label }

        public init(label: String, before: String, after: String) {
            self.label = label
            self.before = before
            self.after = after
        }
    }

    public static func rows(original: ChatTurn, experiment: ChatTurn, change: ChatExperimentChange) -> [Row] {
        let before = ChatTurnSettings(turn: original)
        let after = ChatTurnSettings(turn: experiment)
        var rows: [Row] = []
        switch change {
        case .creativity:
            rows.append(Row(label: "Creativity", before: format(before.temperature), after: format(after.temperature)))
        case .think:
            rows.append(Row(
                label: "Think",
                before: before.effort.map(ChatPlainLanguage.thinkTitle) ?? "—",
                after: after.effort.map(ChatPlainLanguage.thinkTitle) ?? "—"
            ))
        case .model:
            rows.append(Row(label: "Model", before: before.model, after: after.model))
        case .instructions:
            rows.append(Row(label: "Instructions", before: "chat's own", after: "experiment's"))
        }
        rows.append(Row(label: "First words after", before: ChatTimeFormat.duration(ms: original.ttftMs), after: ChatTimeFormat.duration(ms: experiment.ttftMs)))
        rows.append(Row(label: "Total time", before: ChatTimeFormat.duration(ms: original.totalMs), after: ChatTimeFormat.duration(ms: experiment.totalMs)))
        rows.append(Row(label: "Thinking tokens", before: ChatMetricsFormatting.tokenCount(original.thinkingTokens), after: ChatMetricsFormatting.tokenCount(experiment.thinkingTokens)))
        rows.append(Row(label: "Answer tokens", before: ChatMetricsFormatting.tokenCount(original.completionTokens), after: ChatMetricsFormatting.tokenCount(experiment.completionTokens)))
        return rows
    }

    private static func format(_ value: Double?) -> String {
        value.map { String(format: "%.2f", $0) } ?? "—"
    }
}

struct ExperimentCompareCard: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipChatStore
    let experiment: ChatExperiment
    @State private var original: ChatTurn?
    @State private var loadFailed = false
    @State private var expanded = false

    private var newReply: ChatTurn? {
        store.selectedThread?.turns.last(where: { !$0.isUser && !$0.content.isEmpty })
    }

    var body: some View {
        ChatCard {
            HStack(spacing: 6) {
                Image(systemName: "flask")
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Experiment: \(experiment.change.shortLabel)")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer(minLength: 0)
                Button("Back to original") {
                    Task {
                        await store.selectThread(experiment.originalThreadId)
                        store.inspectTurn(experiment.originalReplyTurnId, tab: .learn)
                    }
                }
                .buttonStyle(.borderless)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.accent.swiftUIColor)
            }
            Text("Same message, one change: “\(ChatTurnWalkthrough.snippet(experiment.message, 90))”")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)

            if let original, let newReply, !store.isStreaming {
                compareRows(original: original, new: newReply)
                answer("Before", original.content)
                answer("After", newReply.content)
                Text("What to notice: \(experiment.change.whatToNotice)")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                Text("Models are a bit random, so one run is a hint, not proof. Run the same experiment again to see how much answers vary on their own.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            } else if store.isStreaming || store.isStartingExperiment {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text("Waiting for the new answer…")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            } else if loadFailed {
                Text("The original reply couldn't be found — its chat may have been deleted.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else if newReply == nil {
                Text("No new answer yet. Send the message again from the box below if it didn't go through.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .task(id: experiment.experimentThreadId) {
            original = await store.experimentOriginalReply(for: experiment)
            loadFailed = original == nil
        }
    }

    private func compareRows(original: ChatTurn, new: ChatTurn) -> some View {
        Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 4) {
            GridRow {
                Text("")
                Text("Before").font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                Text("After").font(PipTypeRole.caption.font(in: theme, weight: .semibold))
            }
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            ForEach(ChatExperimentComparison.rows(original: original, experiment: new, change: experiment.change)) { row in
                GridRow {
                    Text(row.label)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Text(row.before)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Text(row.after)
                        .font(PipTypeRole.monospaced.font(in: theme, weight: row.before == row.after ? .regular : .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                }
            }
        }
    }

    static func inlineMarkdown(_ text: String) -> AttributedString {
        (try? AttributedString(
            markdown: text,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        )) ?? AttributedString(text)
    }

    private func answer(_ label: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                if label == "Before" {
                    Button(expanded ? "Show less" : "Show all") { expanded.toggle() }
                        .buttonStyle(.borderless)
                        .font(PipTypeRole.caption.font(in: theme))
                }
            }
            Text(Self.inlineMarkdown(text))
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .lineLimit(expanded ? nil : 6)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
        }
    }
}
