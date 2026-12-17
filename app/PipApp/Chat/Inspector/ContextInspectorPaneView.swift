// Pip · Details → Context: "What Pip sees".
//
// Shows, in order, everything the next message in the selected chat sends to
// the model — instructions, earlier messages, action descriptions, a document
// look-up allowance and the unsent draft — as an engine-built breakdown
// (`GET /threads/{id}/context`). Sizes marked ≈ are the engine's
// 4-characters-per-token estimate; the window size and the "last reply" number
// come straight from the model server and are shown only when it reports them.

import SwiftUI

// MARK: - Pure presentation (unit-tested)

/// One colored slice of the composition bar.
public struct ChatContextSlice: Equatable, Identifiable, Sendable {
    public enum Kind: String, Sendable { case instructions, messages, tools, documents, draft }
    public let kind: Kind
    public let tokens: Int
    public var id: String { kind.rawValue }

    public var title: String {
        switch kind {
        case .instructions: return "Instructions"
        case .messages: return "Conversation"
        case .tools: return "Actions"
        case .documents: return "Documents"
        case .draft: return "Your draft"
        }
    }
}

public enum ChatContextComposition {
    /// Group segments (plus the draft) into the composition bar's slices,
    /// dropping empty ones and keeping a stable order.
    public static func slices(preview: ChatContextPreview?, draftTokens: Int) -> [ChatContextSlice] {
        var totals: [ChatContextSlice.Kind: Int] = [:]
        for segment in preview?.segments ?? [] {
            let kind: ChatContextSlice.Kind
            switch segment.kind {
            case .instructions: kind = .instructions
            case .message: kind = .messages
            case .tools: kind = .tools
            case .documents: kind = .documents
            }
            totals[kind, default: 0] += segment.estimatedTokens
        }
        totals[.draft, default: 0] += draftTokens
        let order: [ChatContextSlice.Kind] = [.instructions, .messages, .documents, .tools, .draft]
        return order.compactMap { kind in
            guard let tokens = totals[kind], tokens > 0 else { return nil }
            return ChatContextSlice(kind: kind, tokens: tokens)
        }
    }

    /// The headline: "≈2.3k of 8k tokens" or "≈2.3k tokens".
    public static func headline(_ budget: ChatContextBudget) -> String {
        let used = ChatPlainLanguage.approxTokens(budget.estimatedTokens)
        if let window = budget.windowTokens {
            return "\(used) of \(ChatContextBudget.compact(window)) tokens"
        }
        return "\(used) tokens"
    }
}

// MARK: - View

struct ContextInspectorPaneView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore

    init(store: PipChatStore) {
        self.store = store
    }

    private var preview: ChatContextPreview? {
        guard let preview = store.contextPreview, preview.threadId == store.selectedThreadId else {
            return nil
        }
        return preview
    }

    private var budget: ChatContextBudget { store.contextBudget }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                if store.selectedThreadId == nil {
                    emptyState
                } else {
                    summaryCard
                    if let preview {
                        orderedList(preview)
                        if !preview.notIncluded.isEmpty {
                            notSentCard(preview.notIncluded)
                        }
                    } else if store.isLoadingContext {
                        ProgressView()
                            .controlSize(.small)
                            .frame(maxWidth: .infinity)
                    } else {
                        Text("Couldn't load the context from the chat engine. Make sure it's running, then refresh.")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                    ThreadRagContextSection(store: store)
                    howMeasured
                }
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
        .task(id: store.selectedThreadId) {
            await store.refreshContext()
        }
    }

    // MARK: Summary

    private var summaryCard: some View {
        ChatCard {
            HStack(alignment: .firstTextBaseline) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("What Pip sees")
                        .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Text("Everything sent to the model with your next message.")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                Spacer(minLength: 0)
                Button {
                    Task { await store.refreshContext() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 11))
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .help("Refresh")
                .accessibilityLabel("Refresh context")
            }

            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(ChatContextComposition.headline(budget))
                    .font(PipTypeRole.title.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .help("A token is a small piece of a word — about four letters of English.")
                if let fraction = budget.fraction {
                    Text("\(Int((fraction * 100).rounded()))% full")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(
                            budget.isNearlyFull
                                ? theme.palette.warning.swiftUIColor
                                : theme.palette.muted.swiftUIColor
                        )
                }
            }

            compositionBar

            if budget.isNearlyFull {
                Label(
                    "This chat is close to the model's limit. Older messages may get cut off — start a new chat or fork from a recent reply.",
                    systemImage: "exclamationmark.triangle"
                )
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.warning.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            }

            VStack(alignment: .leading, spacing: 4) {
                if let measured = preview?.lastMeasuredPromptTokens {
                    factRow(
                        "gauge.with.dots.needle.33percent",
                        preview?.lastMeasuredMultiStep == true
                            ? "Last reply: the model counted \(measured.formatted()) tokens, added up across its steps because it used actions."
                            : "Last reply: the model counted exactly \(measured.formatted()) tokens."
                    )
                }
                if let preview {
                    windowFact(preview.window)
                }
            }
        }
    }

    private var compositionBar: some View {
        let slices = ChatContextComposition.slices(preview: preview, draftTokens: budget.draftTokens)
        let total = max(1, slices.reduce(0) { $0 + $1.tokens })
        // Scale the bar to the window when known so empty space reads as headroom.
        let denominator = Double(max(total, budget.windowTokens ?? total))
        return VStack(alignment: .leading, spacing: 6) {
            GeometryReader { proxy in
                HStack(spacing: 1) {
                    ForEach(slices) { slice in
                        Rectangle()
                            .fill(color(for: slice.kind))
                            .frame(width: max(2, proxy.size.width * Double(slice.tokens) / denominator))
                    }
                    Spacer(minLength: 0)
                }
                .frame(height: 8)
                .background(theme.palette.hairline.swiftUIColor.opacity(0.6))
                .clipShape(Capsule())
            }
            .frame(height: 8)
            .accessibilityHidden(true)

            FlowRow(spacing: 10) {
                ForEach(slices) { slice in
                    HStack(spacing: 4) {
                        Circle()
                            .fill(color(for: slice.kind))
                            .frame(width: 7, height: 7)
                        Text("\(slice.title) \(ChatPlainLanguage.approxTokens(slice.tokens))")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                    .accessibilityElement(children: .combine)
                }
            }
        }
    }

    private func color(for kind: ChatContextSlice.Kind) -> Color {
        switch kind {
        case .instructions: return theme.palette.accent.swiftUIColor
        case .messages: return theme.palette.accent.swiftUIColor.opacity(0.5)
        case .documents: return theme.palette.success.swiftUIColor.opacity(0.8)
        case .tools: return theme.palette.muted.swiftUIColor.opacity(0.55)
        case .draft: return theme.palette.ink.swiftUIColor.opacity(0.35)
        }
    }

    @ViewBuilder
    private func windowFact(_ window: ChatContextWindowInfo) -> some View {
        if let runtime = window.runtimeTokens, let max = window.modelMaxTokens, runtime != max {
            factRow(
                "rectangle.compress.vertical",
                "The model can hold \(max.formatted()) tokens; your server is set to use \(runtime.formatted())."
            )
        } else if let tokens = window.effectiveTokens {
            factRow("rectangle.expand.vertical", "The model can hold \(tokens.formatted()) tokens at once.")
            if !window.note.isEmpty {
                factRow("info.circle", window.note)
            }
        } else {
            factRow(
                "questionmark.circle",
                window.note.isEmpty
                    ? "The model's limit isn't known, so there's no fill level."
                    : "\(window.note) The fill level can't be shown."
            )
        }
    }

    private func factRow(_ symbol: String, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 6) {
            Image(systemName: symbol)
                .font(.system(size: 10))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text(text)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: Ordered list

    private func orderedList(_ preview: ChatContextPreview) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            ChatSectionHeader(
                title: "In the order the model reads it",
                subtitle: preview.segments.contains(where: { $0.kind == .message })
                    ? "Click a reply to see how Pip came up with it."
                    : nil
            )
            VStack(spacing: 0) {
                ForEach(Array(preview.segments.enumerated()), id: \.element.id) { index, segment in
                    if index > 0 { PipHairline(.horizontal) }
                    segmentRow(segment)
                }
                if budget.draftTokens > 0 {
                    PipHairline(.horizontal)
                    row(
                        symbol: "pencil",
                        title: "Your new message",
                        preview: store.composerDraft.trimmingCharacters(in: .whitespacesAndNewlines),
                        size: ChatPlainLanguage.approxTokens(budget.draftTokens),
                        detail: nil,
                        action: nil
                    )
                }
            }
            .background(
                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                    .fill(theme.palette.canvas.swiftUIColor)
            )
            .overlay(
                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                    .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
            )
        }
    }

    private func segmentRow(_ segment: ChatContextSegment) -> some View {
        let action: (() -> Void)?
        switch segment.kind {
        case .instructions:
            action = { store.selectInspectorTab(.settings) }
        case .message where segment.role == "assistant":
            action = segment.turnId.map { turnId in { store.inspectTurn(turnId, tab: .reasoning) } }
        case .tools:
            action = { store.selectInspectorTab(.tools) }
        default:
            action = nil
        }
        return row(
            symbol: ChatPlainLanguage.segmentSymbol(segment.kind, role: segment.role),
            title: segment.label,
            preview: segment.preview,
            size: ChatPlainLanguage.approxTokens(segment.estimatedTokens),
            detail: segment.detail.isEmpty ? nil : segment.detail,
            action: action
        )
    }

    @ViewBuilder
    private func row(
        symbol: String,
        title: String,
        preview: String,
        size: String,
        detail: String?,
        action: (() -> Void)?
    ) -> some View {
        let content = HStack(alignment: .top, spacing: 10) {
            Image(systemName: symbol)
                .font(.system(size: 11))
                .frame(width: 16)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .padding(.top, 2)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if !preview.isEmpty {
                    Text(preview)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(2)
                }
                if let detail {
                    Text(detail)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(3)
                }
            }
            Spacer(minLength: 0)
            Text(size)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .contentShape(Rectangle())

        if let action {
            Button(action: action) { content }
                .buttonStyle(.plain)
                .accessibilityLabel("\(title), \(size)")
        } else {
            content
                .accessibilityElement(children: .combine)
        }
    }

    private func notSentCard(_ notes: [String]) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            ChatSectionHeader(title: "Not sent")
            ForEach(notes, id: \.self) { note in
                factRow("eye.slash", note)
            }
        }
    }

    private var howMeasured: some View {
        ChatTechnicalFold(title: "How this is measured") {
            Text(
                "Sizes marked ≈ are estimates (about 4 characters per token). "
                    + "“Last reply” is the exact count the model server reported. "
                    + "The limit comes from \(windowSourceLabel)."
            )
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .fixedSize(horizontal: false, vertical: true)
            if let preview, !preview.modelId.isEmpty {
                Text("Model: \(preview.modelId)")
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .textSelection(.enabled)
            }
        }
    }

    private var windowSourceLabel: String {
        switch preview?.window.source {
        case "ollama_show": return "Ollama"
        case "lmstudio_models": return "LM Studio"
        default: return "nowhere yet — this server doesn't report it"
        }
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: "text.below.photo")
                .font(.system(size: 22))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("Start a chat to see what Pip sees.")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, PipSpacing.betweenSections)
    }
}

/// Minimal wrapping row for legend chips.
struct FlowRow: Layout {
    var spacing: CGFloat = 8
    var lineSpacing: CGFloat = 4

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .infinity
        var x: CGFloat = 0
        var y: CGFloat = 0
        var lineHeight: CGFloat = 0
        var widest: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0, x + size.width > maxWidth {
                y += lineHeight + lineSpacing
                x = 0
                lineHeight = 0
            }
            x += size.width + spacing
            widest = max(widest, x - spacing)
            lineHeight = max(lineHeight, size.height)
        }
        return CGSize(width: min(widest, maxWidth), height: y + lineHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var lineHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX, x + size.width > bounds.maxX {
                y += lineHeight + lineSpacing
                x = bounds.minX
                lineHeight = 0
            }
            subview.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            lineHeight = max(lineHeight, size.height)
        }
    }
}
