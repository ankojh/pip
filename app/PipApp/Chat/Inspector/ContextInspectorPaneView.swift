// Pip · Details → Context: "What Pip sees".
//
// Shows, in order, everything the next message in the selected chat sends to
// the model — instructions, earlier messages, action descriptions, a document
// look-up allowance and the unsent draft — as an engine-built breakdown
// (`GET /threads/{id}/context`). Sizes marked ≈ are the engine's
// 4-characters-per-token estimate; the window size and the "last reply" number
// come straight from the model server and are shown only when it reports them.

import AppKit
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
                subtitle: "Click any piece to read exactly what the model gets. You can edit or leave out earlier messages — your chat itself stays as it was."
            )
            VStack(spacing: 0) {
                ForEach(Array(preview.segments.enumerated()), id: \.element.id) { index, segment in
                    if index > 0 { PipHairline(.horizontal) }
                    ContextSegmentRow(store: store, segment: segment, isBusy: store.isStreaming)
                }
                if budget.draftTokens > 0 {
                    PipHairline(.horizontal)
                    ContextSegmentRow(
                        store: store,
                        segment: ChatContextSegment(
                            kind: .message,
                            label: "Your new message (not sent yet)",
                            role: "user",
                            estimatedTokens: budget.draftTokens,
                            preview: store.composerDraft.trimmingCharacters(in: .whitespacesAndNewlines),
                            text: store.composerDraft
                        ),
                        isBusy: true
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
            if !preview.rawRequest.isEmpty {
                rawRequest(preview.rawRequest)
            }
        }
    }

    private func rawRequest(_ json: String) -> some View {
        ChatTechnicalFold(title: "Raw request (exactly what is sent)") {
            Text("The exact messages and action definitions the engine sends next, as JSON. Your new message is added at the end, and document passages (if on) are added to it when you send.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button {
                    let pasteboard = NSPasteboard.general
                    pasteboard.clearContents()
                    pasteboard.setString(json, forType: .string)
                } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                        .font(PipTypeRole.caption.font(in: theme))
                }
                .buttonStyle(.borderless)
            }
            ScrollView(.horizontal) {
                Text(json)
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .textSelection(.enabled)
                    .fixedSize(horizontal: true, vertical: true)
                    .padding(8)
            }
            .frame(maxHeight: 420)
            .background(theme.palette.panel.swiftUIColor)
            .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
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
                    + "Cache: “reused from cache” is the server's own count of input it didn't have to re-read (only some servers report it); "
                    + "“loaded in memory” comes from Ollama and means the next reply won't wait for the model to load. "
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
        case "model_config": return "the model's own config.json file"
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

// MARK: - Cache summary (unit-tested)

/// Plain lines about the model's cache, built only from what the server
/// reported. "Prompt cache" = input the server reused instead of re-reading;
/// "memory" = whether the model is loaded (Ollama) and for how long.
public enum ChatCacheSummary {
    public static func memoryLine(_ memory: ChatModelMemoryInfo?, now: Date = Date()) -> String {
        guard let memory else { return "Model memory: not known yet" }
        switch memory.loaded {
        case true?:
            var line = memory.source == "mlx_worker" ? "Model loaded in Pip" : "Model loaded in memory"
            if let size = memory.sizeBytes {
                line += " (\(ByteCountFormatter.string(fromByteCount: Int64(size), countStyle: .memory)))"
            }
            if let cache = memory.cacheBytes, cache > 0 {
                line += " · Metal cache \(ByteCountFormatter.string(fromByteCount: Int64(cache), countStyle: .memory))"
            }
            if let until = expiry(memory.expiresAt), until > now {
                let formatter = DateFormatter()
                formatter.timeStyle = .short
                line += " · stays until \(formatter.string(from: until))"
            }
            return line
        case false?:
            return memory.note.isEmpty
                ? "Model not loaded — the next reply will start slower while it loads"
                : memory.note
        case nil:
            return memory.note.isEmpty ? "Model memory: not reported by this server" : memory.note
        }
    }

    public static func promptCacheLine(_ preview: ChatContextPreview?) -> String? {
        guard let preview else { return nil }
        if preview.memory.rereadsWholeChat, preview.lastCachedPromptTokens == nil {
            return "Prompt cache: not used — Pip re-reads the whole chat on every message"
        }
        guard let measured = preview.lastMeasuredPromptTokens else { return nil }
        guard let cached = preview.lastCachedPromptTokens else {
            return "Prompt cache: this server doesn't report reuse"
        }
        let share = measured > 0 ? Int((Double(cached) / Double(measured) * 100).rounded()) : 0
        return "Last reply reused \(cached.formatted()) of \(measured.formatted()) input tokens from cache (\(share)%)"
    }

    static func expiry(_ text: String?) -> Date? {
        guard let text else { return nil }
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = formatter.date(from: text) { return date }
        formatter.formatOptions = [.withInternetDateTime]
        return formatter.date(from: text)
    }
}

/// Always-visible strip at the top of the Details panel: how full the context
/// window is and what the cache is doing. Click to open Context.
struct ChatContextStatusStrip: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipChatStore

    private var preview: ChatContextPreview? {
        guard let preview = store.contextPreview, preview.threadId == store.selectedThreadId else { return nil }
        return preview
    }

    var body: some View {
        let budget = store.contextBudget
        Button {
            store.selectInspectorTab(.context)
        } label: {
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    Text("Context window")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Spacer(minLength: 0)
                    Text(
                        store.selectedThreadId == nil
                            ? "No chat yet"
                            : ChatContextComposition.headline(budget)
                                + (budget.fraction.map { " · \(Int(($0 * 100).rounded()))%" } ?? " · limit unknown")
                    )
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(
                        budget.isNearlyFull ? theme.palette.warning.swiftUIColor : theme.palette.muted.swiftUIColor
                    )
                    .monospacedDigit()
                }
                ChatContextGauge(fraction: budget.fraction, height: 5)
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Text("Cache")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(ChatCacheSummary.memoryLine(preview?.memory))
                        if let line = ChatCacheSummary.promptCacheLine(preview) {
                            Text(line)
                        }
                    }
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                }
            }
            .padding(.horizontal, PipSpacing.drawerHorizontal)
            .padding(.vertical, 10)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("How much the model can hold at once, and what it is keeping ready. Click for the full breakdown.")
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Context window and cache")
    }
}


// MARK: - One piece of the context: read it in full, edit it, leave it out

struct ContextSegmentRow: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipChatStore
    let segment: ChatContextSegment
    /// True while a reply is streaming (edits wait) or for the unsent draft.
    let isBusy: Bool

    @State private var expanded = false
    @State private var editing = false
    @State private var draft = ""
    @State private var showsOriginal = false

    private var isEditableMessage: Bool {
        segment.kind == .message && segment.turnId != nil
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Button {
                withAnimation(theme.animation(.standard)) { expanded.toggle() }
            } label: {
                header
            }
            .buttonStyle(.plain)
            .accessibilityLabel("\(segment.label), \(ChatPlainLanguage.approxTokens(segment.estimatedTokens)) tokens")
            .accessibilityHint(expanded ? "Collapse" : "Show the full text")

            if expanded {
                VStack(alignment: .leading, spacing: 8) {
                    if editing {
                        editor
                    } else {
                        fullText
                        actions
                    }
                }
                .padding(.leading, 26)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
        .opacity(segment.excluded ? 0.6 : 1)
    }

    private var header: some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: ChatPlainLanguage.segmentSymbol(segment.kind, role: segment.role))
                .font(.system(size: 11))
                .frame(width: 16)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .padding(.top, 2)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(segment.label)
                        .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .strikethrough(segment.excluded)
                    if segment.edited { badge("Edited", theme.palette.accent.swiftUIColor) }
                    if segment.excluded { badge("Left out", theme.palette.warning.swiftUIColor) }
                }
                if !expanded, !segment.preview.isEmpty {
                    Text(segment.preview)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(2)
                }
                if !segment.detail.isEmpty, !expanded || segment.kind == .documents {
                    Text(segment.detail)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(expanded ? nil : 3)
                }
            }
            Spacer(minLength: 0)
            Text(ChatPlainLanguage.approxTokens(segment.estimatedTokens))
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Image(systemName: "chevron.right")
                .font(.system(size: 9, weight: .semibold))
                .rotationEffect(.degrees(expanded ? 90 : 0))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .padding(.top, 3)
                .accessibilityHidden(true)
        }
        .contentShape(Rectangle())
    }

    private func badge(_ text: String, _ color: Color) -> some View {
        Text(text)
            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
            .foregroundStyle(color)
            .padding(.horizontal, 6)
            .padding(.vertical, 1)
            .background(Capsule().fill(color.opacity(0.12)))
    }

    @ViewBuilder
    private var fullText: some View {
        if segment.kind == .documents {
            Text("Passages are found when you send, so they can't be shown in advance. After a reply, its sources appear under it in the chat.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            VStack(alignment: .leading, spacing: 4) {
                Text(segment.kind == .tools ? "Sent to the model as:" : (segment.edited ? "The model gets (edited):" : "The model gets:"))
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                ScrollView {
                    Text(segment.text.isEmpty ? "(empty)" : segment.text)
                        .font((segment.kind == .tools ? PipTypeRole.monospaced : PipTypeRole.caption).font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(8)
                }
                .frame(maxHeight: 260)
                .background(theme.palette.panel.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
                if segment.edited {
                    DisclosureGroup(isExpanded: $showsOriginal) {
                        Text(segment.originalText)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(.top, 4)
                    } label: {
                        Text("What the chat shows (original)")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var actions: some View {
        HStack(spacing: 8) {
            switch segment.kind {
            case .message where isEditableMessage:
                Button("Edit what the model sees") {
                    draft = segment.text
                    editing = true
                }
                .disabled(isBusy)
                Button(segment.excluded ? "Put back" : "Leave out") {
                    guard let turnId = segment.turnId else { return }
                    Task { await store.setTurnExcluded(turnId: turnId, excluded: !segment.excluded) }
                }
                .disabled(isBusy)
                if segment.edited || segment.excluded {
                    Button("Reset to original") {
                        guard let turnId = segment.turnId else { return }
                        Task { await store.resetTurnContext(turnId: turnId) }
                    }
                    .disabled(isBusy)
                }
                if segment.role == "assistant", let turnId = segment.turnId {
                    Button("How was this made?") { store.inspectTurn(turnId, tab: .learn) }
                }
            case .instructions:
                Button("Edit instructions") {
                    draft = segment.text
                    editing = true
                }
                .disabled(isBusy || store.selectedThreadId == nil)
            case .tools:
                Button("Turn actions on or off") { store.selectInspectorTab(.tools) }
            default:
                EmptyView()
            }
        }
        .buttonStyle(.bordered)
        .controlSize(.small)
        if isBusy, isEditableMessage {
            Text("Editing waits until Pip finishes answering.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private var editor: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(
                segment.kind == .instructions
                    ? "These become this chat's own instructions."
                    : "The model will get this instead of the original from your next message on. The chat keeps showing the original."
            )
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .fixedSize(horizontal: false, vertical: true)
            TextEditor(text: $draft)
                .font(PipTypeRole.caption.font(in: theme))
                .scrollContentBackground(.hidden)
                .padding(6)
                .frame(minHeight: 80, maxHeight: 240)
                .background(theme.palette.panel.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                        .stroke(theme.palette.accent.swiftUIColor.opacity(0.5), lineWidth: 1)
                )
                .accessibilityLabel("Edit what the model sees")
            HStack(spacing: 8) {
                Text("≈\(ChatContextBudget.estimate(chars: draft.count)) tokens")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Button("Cancel") { editing = false }
                    .buttonStyle(.borderless)
                Button("Save") {
                    let text = draft
                    editing = false
                    Task {
                        if segment.kind == .instructions {
                            await store.updateSelectedThreadInstructions(
                                text.trimmingCharacters(in: .whitespacesAndNewlines)
                            )
                        } else if let turnId = segment.turnId {
                            await store.editTurnContext(turnId: turnId, text: text)
                        }
                    }
                }
                .buttonStyle(.borderedProminent)
                .disabled(isBusy)
            }
            .controlSize(.small)
        }
    }
}
