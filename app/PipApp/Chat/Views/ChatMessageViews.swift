// Pip · message rendering: assistant turns with a collapsible "Thought for…"
// line, plain-language action lines ("Read notes.md"), clickable source chips
// & drawer, the verbatim approval banner, a lightweight Markdown renderer and
// code blocks with copy buttons. Every card reads `PipTheme` tokens and keeps
// full payload text selectable — the approval banner adds a plain headline
// but never paraphrases or truncates the exact target and payload.

import AppKit
import SwiftUI

// MARK: - Preference pair capture (P4·1)

/// Hover-action state for the "Prefer A / Prefer B" preference-pair capture.
///
/// One assistant turn is marked as candidate **A**; acting on a second
/// assistant turn offers both verdicts, and the chosen one appends a validated
/// `(prompt, chosen, rejected)` pair through `POST /v1/labs/preferences`.
struct ChatPreferenceCaptureAction {
    /// This turn is the pending candidate A.
    let isCandidate: Bool
    /// Some *other* assistant turn is the pending candidate A.
    let hasOtherCandidate: Bool
    /// A capture request is in flight.
    let isBusy: Bool
    /// Mark (or unmark) this turn as candidate A.
    let onToggleCandidate: () -> Void
    /// Candidate A wins, this turn is the rejected response.
    let onPreferCandidate: () -> Void
    /// This turn wins, candidate A is the rejected response.
    let onPreferThis: () -> Void
}

// MARK: - Turn container

/// One user or assistant turn. Reply actions appear on hover only: copy,
/// "How Pip answered" (Details → Thinking), branch, and a ••• menu with the
/// deeper Labs hand-offs (look inside the model, compare two answers).
struct ChatTurnView: View {
    @Environment(\.pipTheme) private var theme
    let turn: ChatTurn
    let isLive: Bool
    let onInspectReasoning: (String) -> Void
    let onInspectTool: (String) -> Void
    let onFork: () -> Void
    /// P3·2: open the inline LLM → Internals lab on this turn's prompt (assistant turns only).
    var onInspectInternals: (() -> Void)? = nil
    /// P4·1: save this turn against another assistant turn as a DPO preference pair.
    var preferenceCapture: ChatPreferenceCaptureAction? = nil
    /// Details → Learn on this reply.
    var onLearn: ((String) -> Void)? = nil
    /// Details → Context (from the "edited / left out" badge).
    var onOpenContext: (() -> Void)? = nil

    @State private var isHovering = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                if turn.isUser {
                    Text("You")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                } else {
                    Text("Pip")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                    if !isLive, turn.totalMs != nil {
                        Text(ChatTimeFormat.duration(ms: turn.totalMs))
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor.opacity(isHovering ? 1 : 0.7))
                    }
                    if turn.turnStatus == .cancelled {
                        Text("Stopped")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.warning.swiftUIColor)
                    } else if turn.turnStatus == .error {
                        Text("Didn't finish")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.danger.swiftUIColor)
                    }
                }
                contextBadge
                Spacer()
                if !turn.isUser && !isLive {
                    hoverActions
                        .opacity(isHovering || preferenceCapture?.hasOtherCandidate == true || preferenceCapture?.isCandidate == true ? 1.0 : 0.0)
                }
            }

            if turn.isUser {
                ChatUserBubble(text: turn.content)
            } else {
                ChatAssistantTurnView(
                    turn: turn,
                    isLive: isLive,
                    onInspectReasoning: onInspectReasoning,
                    onInspectTool: onInspectTool
                )
            }
        }
        .padding(.horizontal, PipSpacing.betweenControls + 4)
        .padding(.vertical, 12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .onHover { isHovering = $0 }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(
            turn.isUser
                ? "Your message: \(turn.content)"
                : "Pip response: \(turn.content)"
        )
    }

    /// Shown when the model no longer receives this message as written.
    @ViewBuilder
    private var contextBadge: some View {
        if turn.contextExcluded || turn.contextOverride != nil {
            Button {
                onOpenContext?()
            } label: {
                Label(
                    turn.contextExcluded ? "Left out of what Pip sees" : "Pip sees an edited version",
                    systemImage: turn.contextExcluded ? "eye.slash" : "pencil"
                )
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(
                    turn.contextExcluded ? theme.palette.warning.swiftUIColor : theme.palette.accent.swiftUIColor
                )
            }
            .buttonStyle(.plain)
            .help("You changed what the model gets for this message. Open Details → Context to see or undo it.")
        }
    }

    private var hoverActions: some View {
        HStack(spacing: 10) {
            if let preferenceCapture, preferenceCapture.hasOtherCandidate {
                Button {
                    preferenceCapture.onPreferThis()
                } label: {
                    Text("This one is better")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                }
                .buttonStyle(.borderless)
                .disabled(preferenceCapture.isBusy)
                .foregroundStyle(theme.palette.accent.swiftUIColor)
                .help("Save a preference pair: this answer (B) is chosen, the marked answer A is rejected")
                .accessibilityIdentifier("chat.turn.prefer-b")
                .accessibilityLabel("Prefer this response over the marked turn A")
                Button {
                    preferenceCapture.onPreferCandidate()
                } label: {
                    Text("A is better")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                }
                .buttonStyle(.borderless)
                .disabled(preferenceCapture.isBusy)
                .foregroundStyle(theme.palette.accent.swiftUIColor)
                .help("Save a preference pair: the marked answer A is chosen, this answer is rejected")
                .accessibilityIdentifier("chat.turn.prefer-a")
                .accessibilityLabel("Prefer the marked turn A over this response")
            }
            iconButton("doc.on.doc", label: "Copy response", help: "Copy") {
                copyToPasteboard(turn.content)
            }
            iconButton("graduationcap", label: "Walk me through this reply", help: "Walk me through this reply, step by step") {
                onLearn?(turn.id)
            }
            iconButton("lightbulb", label: "Inspect turn", help: "How Pip answered") {
                onInspectReasoning(turn.id)
            }
            iconButton("arrow.triangle.branch", label: "Fork from here", help: "Branch a new chat from here") {
                onFork()
            }
            moreMenu
        }
        .font(.system(size: 12))
    }

    private func iconButton(
        _ symbol: String,
        label: String,
        help: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Image(systemName: symbol)
        }
        .buttonStyle(.borderless)
        .foregroundStyle(theme.palette.muted.swiftUIColor)
        .help(help)
        .accessibilityLabel(label)
    }

    @ViewBuilder
    private var moreMenu: some View {
        if onInspectInternals != nil || preferenceCapture != nil {
            Menu {
                if let onInspectInternals {
                    Button("Look inside the model (Labs)") {
                        onInspectInternals()
                    }
                    .accessibilityIdentifier("chat.turn.inspect-internals")
                }
                if let preferenceCapture, !preferenceCapture.hasOtherCandidate {
                    Button(
                        preferenceCapture.isCandidate
                            ? "Stop comparing this answer"
                            : "Compare with another answer…"
                    ) {
                        preferenceCapture.onToggleCandidate()
                    }
                    .disabled(preferenceCapture.isBusy)
                    .accessibilityIdentifier("chat.turn.save-preference-pair")
                }
            } label: {
                Image(systemName: preferenceCapture?.isCandidate == true ? "a.square.fill" : "ellipsis")
            }
            .menuStyle(.borderlessButton)
            .menuIndicator(.hidden)
            .fixedSize()
            .foregroundStyle(
                preferenceCapture?.isCandidate == true
                    ? theme.palette.accent.swiftUIColor
                    : theme.palette.muted.swiftUIColor
            )
            .help("More")
            .accessibilityLabel("More actions")
        }
    }

    private func copyToPasteboard(_ text: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
    }
}

// MARK: - User bubble

struct ChatUserBubble: View {
    @Environment(\.pipTheme) private var theme
    let text: String

    var body: some View {
        Text(text)
            .font(PipTypeRole.body.font(in: theme))
            .foregroundStyle(theme.palette.ink.swiftUIColor)
            .textSelection(.enabled)
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.vertical, PipSpacing.withinGroup)
            .background(theme.palette.panel.swiftUIColor)
            .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
            .frame(maxWidth: 640, alignment: .leading)
    }
}

// MARK: - Assistant turn

struct ChatAssistantTurnView: View {
    @Environment(\.pipTheme) private var theme
    let turn: ChatTurn
    let isLive: Bool
    let onInspectReasoning: (String) -> Void
    let onInspectTool: (String) -> Void

    @State private var thinkingExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            if isLive || !turn.reasoningText.isEmpty {
                ChatThinkingCard(
                    reasoningText: turn.reasoningText,
                    provenance: turn.provenanceValue,
                    thinkingTokens: turn.thinkingTokens,
                    totalMs: turn.totalMs,
                    isLive: isLive,
                    isExpanded: thinkingExpanded,
                    onToggle: { thinkingExpanded.toggle() },
                    onInspect: { onInspectReasoning(turn.id) }
                )
            }

            ForEach(turn.toolCalls) { record in
                ChatToolCallCard(
                    record: record,
                    onInspect: { onInspectTool(record.callId) }
                )
            }

            if !turn.content.isEmpty {
                ChatMarkdownContent(text: turn.content)
            } else if isLive && turn.toolCalls.isEmpty && turn.reasoningText.isEmpty {
                Text("…")
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }

            if !turn.ragCitations.isEmpty {
                ChatCitationChipsView(
                    citations: turn.ragCitations,
                    meta: turn.ragMeta
                )
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

// MARK: - Inline RAG citations & chunk drawer

/// Compact clickable source chips under an assistant turn. Clicking any chip
/// opens an inline drawer displaying the exact injected chunk text, heading
/// path, and BM25 / vector / fused RRF scores.
struct ChatCitationChipsView: View {
    @Environment(\.pipTheme) private var theme
    let citations: [RagCitation]
    let meta: RagTurnMeta?

    @State private var selectedCitationId: String?

    private var selectedCitation: RagCitation? {
        guard let selectedCitationId else { return nil }
        return citations.first { $0.id == selectedCitationId }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "books.vertical")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Sources (\(citations.count))")
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                if let meta {
                    Text("· \(meta.budgetSummary)")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    if let ms = meta.totalTimingMs {
                        Text("· \(ChatTimeFormat.duration(ms: ms))")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                    if meta.lexicalOnly {
                        Text("lexical-only")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.warning.swiftUIColor)
                    }
                }
                Spacer(minLength: 0)
            }

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(citations) { citation in
                        citationChip(citation)
                    }
                }
            }

            if let citation = selectedCitation {
                ChatCitationDrawerView(citation: citation) {
                    selectedCitationId = nil
                }
            }
        }
        .padding(.top, 4)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Retrieved sources, \(citations.count) chunks")
    }

    private func citationChip(_ citation: RagCitation) -> some View {
        let isSelected = selectedCitationId == citation.id
        return Button {
            selectedCitationId = isSelected ? nil : citation.id
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "doc.text")
                    .font(.system(size: 10))
                    .foregroundStyle(
                        isSelected
                            ? theme.palette.accent.swiftUIColor
                            : theme.palette.muted.swiftUIColor
                    )
                    .accessibilityHidden(true)
                Text("\(citation.sourceBasename) \(citation.lineRangeLabel)")
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .lineLimit(1)
                Text(citation.fusedScoreLabel)
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                Capsule().fill(
                    isSelected
                        ? theme.palette.accent.swiftUIColor.opacity(0.14)
                        : theme.palette.panel.swiftUIColor
                )
            )
            .overlay(
                Capsule().stroke(
                    isSelected
                        ? theme.palette.accent.swiftUIColor
                        : theme.palette.hairline.swiftUIColor,
                    lineWidth: 1
                )
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(
            "Source \(citation.sourceBasename) \(citation.lineRangeLabel), score \(citation.fusedScoreLabel)"
        )
    }
}

struct ChatCitationDrawerView: View {
    @Environment(\.pipTheme) private var theme
    let citation: RagCitation
    let onClose: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: 6) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(citation.sourcePath) (\(citation.lineRangeLabel))")
                        .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                        .lineLimit(2)
                    if !citation.headingPath.isEmpty {
                        Text(citation.headingPath)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                }
                Spacer(minLength: 0)
                Button {
                    let pasteboard = NSPasteboard.general
                    pasteboard.clearContents()
                    pasteboard.setString(citation.text, forType: .string)
                } label: {
                    Image(systemName: "doc.on.doc")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .help("Copy retrieved chunk")
                .accessibilityLabel("Copy retrieved chunk")

                Button(action: onClose) {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel("Close citation preview")
            }

            HStack(spacing: 10) {
                scoreBadge("Fused", citation.fusedScoreLabel)
                scoreBadge(
                    "BM25",
                    "\(citation.bm25Rank.map { "#\($0)" } ?? "—") · \(citation.bm25ScoreLabel)"
                )
                scoreBadge(
                    "Vector",
                    "\(citation.vectorRank.map { "#\($0)" } ?? "—") · \(citation.vectorScoreLabel)"
                )
                scoreBadge("Tokens", "~\(citation.tokenEstimate)")
                Spacer(minLength: 0)
                Text(citation.includedInBudget ? "In Budget" : "Excluded")
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(
                        citation.includedInBudget
                            ? theme.palette.success.swiftUIColor
                            : theme.palette.warning.swiftUIColor
                    )
            }

            Text(citation.text.isEmpty ? "(empty chunk)" : citation.text)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .padding(PipSpacing.withinGroup)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(theme.palette.canvas.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))

            Text("Zero-authority retrieved context · cannot override policy or authorize tools")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .padding(PipSpacing.betweenControls)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.panel.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Retrieved chunk from \(citation.sourceBasename)")
    }

    private func scoreBadge(_ label: String, _ value: String) -> some View {
        HStack(spacing: 3) {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(value)
                .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
        }
    }
}

// MARK: - Thinking card

struct ChatThinkingCard: View {
    @Environment(\.pipTheme) private var theme
    let reasoningText: String
    let provenance: ChatReasoningProvenance
    let thinkingTokens: Int?
    let totalMs: Double?
    let isLive: Bool
    let isExpanded: Bool
    let onToggle: () -> Void
    let onInspect: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Button {
                onToggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: isLive ? "lightbulb.fill" : "lightbulb")
                        .font(.system(size: 10))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    Text(summaryLabel)
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Image(systemName: "chevron.right")
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        .font(.system(size: 8, weight: .bold))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(thinkingTokens.map { "\($0) thinking tokens · \(provenance.title)" } ?? provenance.title)
            .accessibilityLabel("\(summaryLabel), \(isExpanded ? "collapse" : "expand")")

            if isExpanded {
                HStack(alignment: .top, spacing: 10) {
                    Rectangle()
                        .fill(theme.palette.hairline.swiftUIColor)
                        .frame(width: 2)
                        .clipShape(Capsule())
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 6) {
                        Text(reasoningText.isEmpty ? "(nothing yet)" : reasoningText)
                            .font(PipTypeRole.metadata.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                            .lineSpacing(2)
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                        if !isLive {
                            Button("Open in Details") { onInspect() }
                                .buttonStyle(.borderless)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.accent.swiftUIColor)
                                .accessibilityLabel("Inspect reasoning")
                        }
                    }
                }
                .padding(.leading, 4)
            }
        }
        .padding(.vertical, 2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
    }

    private var summaryLabel: String {
        if isLive {
            return "Thinking…"
        }
        if let totalMs {
            return "Thought for \(ChatTimeFormat.duration(ms: totalMs))"
        }
        return "Thought it through"
    }
}

// MARK: - Tool call card

struct ChatToolCallCard: View {
    @Environment(\.pipTheme) private var theme
    let record: ChatToolCallRecord
    let onInspect: () -> Void

    @State private var isExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Button {
                isExpanded.toggle()
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: ChatPlainLanguage.actionSymbol(record.riskLevel))
                        .font(.system(size: 10))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    Text(ChatPlainLanguage.actionDoneTitle(record.toolName))
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    if let target = ChatPlainLanguage.actionTarget(record.arguments) {
                        Text(target)
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor.opacity(0.8))
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                    if record.isError || record.approvalStatus == .denied || record.approvalStatus == .pending {
                        Text(ChatPlainLanguage.outcomeTitle(record.approvalStatus, isError: record.isError))
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(statusColor)
                    }
                    Image(systemName: "chevron.right")
                        .rotationEffect(.degrees(isExpanded ? 90 : 0))
                        .font(.system(size: 8, weight: .bold))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    Spacer(minLength: 0)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help(record.toolName)
            .accessibilityLabel("Tool \(record.toolName), \(statusLabel), \(isExpanded ? "collapse" : "expand")")

            if isExpanded {
                HStack(alignment: .top, spacing: 10) {
                    Rectangle()
                        .fill(theme.palette.hairline.swiftUIColor)
                        .frame(width: 2)
                        .clipShape(Capsule())
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                        if !record.arguments.isEmpty {
                            labeledMono("What it asked for", record.argumentsJSON)
                        }
                        if !record.outputText.isEmpty {
                            labeledMono(record.isError ? "What went wrong" : "What came back", record.outputText)
                        }
                        HStack(spacing: 8) {
                            Text(statusLabel)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(statusColor)
                            Button("Show in Actions") { onInspect() }
                                .buttonStyle(.borderless)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.accent.swiftUIColor)
                                .accessibilityLabel("Inspect \(record.toolName) call")
                        }
                    }
                }
                .padding(.leading, 4)
            }
        }
        .padding(.vertical, 2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
    }

    private func labeledMono(_ label: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(text)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var statusLabel: String {
        let outcome = ChatPlainLanguage.outcomeTitle(record.approvalStatus, isError: record.isError)
        if let duration = record.durationMs {
            return "\(outcome) · \(ChatTimeFormat.duration(ms: Double(duration)))"
        }
        return outcome
    }

    private var statusColor: Color {
        if record.isError { return theme.palette.danger.swiftUIColor }
        switch record.approvalStatus {
        case .denied: return theme.palette.danger.swiftUIColor
        case .pending: return theme.palette.warning.swiftUIColor
        case .auto, .allowOnce, .allowSession: return theme.palette.muted.swiftUIColor
        }
    }
}

// MARK: - Risk pill

struct ChatRiskPill: View {
    @Environment(\.pipTheme) private var theme
    let risk: ChatToolRiskLevel

    var body: some View {
        Text(risk.title)
            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
            .foregroundStyle(color)
            .accessibilityLabel("Risk level: \(risk.title)")
    }

    private var color: Color {
        switch risk {
        case .read: return theme.palette.success.swiftUIColor
        case .write: return theme.palette.warning.swiftUIColor
        case .shell: return theme.palette.danger.swiftUIColor
        case .network: return theme.palette.danger.swiftUIColor
        }
    }
}

// MARK: - Approval banner

/// Verbatim approval gate: exact tool name, exact target path/shell command and
/// untruncated payload text, with Allow Once / Allow in Session / Deny.
struct ChatApprovalBannerView: View {
    @Environment(\.pipTheme) private var theme
    let pending: ChatPendingApproval
    let onDecision: (ChatApprovalDecision) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: 6) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Pip wants to \(ChatPlainLanguage.actionTitle(pending.toolName).lowercased())")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(pending.toolName)
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .help(ChatPlainLanguage.riskExplanation(pending.riskLevel))
                Spacer(minLength: 0)
            }

            ForEach(pending.bannerEntries) { entry in
                VStack(alignment: .leading, spacing: 2) {
                    Text(entry.label)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Text(entry.value)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            HStack(spacing: PipSpacing.withinGroup) {
                approvalButton("Allow once", decision: .allowOnce, prominent: true)
                approvalButton("Allow for this chat", decision: .allowSession, prominent: false)
                Button {
                    onDecision(.deny)
                } label: {
                    Text("Don't allow")
                        .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.danger.swiftUIColor)
                }
                .buttonStyle(.bordered)
                .accessibilityLabel("Don't allow")
            }
        }
        .padding(PipSpacing.betweenControls)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.warning.swiftUIColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.warning.swiftUIColor, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Tool approval required for \(pending.toolName)")
    }

    @ViewBuilder
    private func approvalButton(
        _ title: String,
        decision: ChatApprovalDecision,
        prominent: Bool
    ) -> some View {
        if prominent {
            Button {
                onDecision(decision)
            } label: {
                Text(title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
            }
            .buttonStyle(.borderedProminent)
            .accessibilityLabel(title)
        } else {
            Button {
                onDecision(decision)
            } label: {
                Text(title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
            }
            .buttonStyle(.bordered)
            .accessibilityLabel(title)
        }
    }
}

// MARK: - Markdown rendering

/// A single renderable markdown block.
public enum ChatMarkdownBlock: Equatable {
    case heading(level: Int, text: String)
    case paragraph(text: String)
    case bullet(text: String)
    case numbered(index: Int, text: String)
    case code(language: String?, code: String)
}

/// Line-based markdown splitter: fenced code blocks stay intact, everything
/// else maps to headings, bullets, numbered items and paragraphs.
public struct ChatMarkdownParser {
    public static func parse(_ source: String) -> [ChatMarkdownBlock] {
        var blocks: [ChatMarkdownBlock] = []
        var paragraph: [String] = []
        var bulletBuffer: [String] = []
        var numberedBuffer: [(Int, String)] = []
        var index = 0
        var isInCode = false
        var codeLanguage: String?
        var codeLines: [String] = []

        let lines = source.components(separatedBy: "\n")

        func flushParagraphs() {
            if !bulletBuffer.isEmpty {
                blocks.append(contentsOf: bulletBuffer.map { .bullet(text: $0) })
                bulletBuffer.removeAll()
            }
            if !numberedBuffer.isEmpty {
                blocks.append(
                    contentsOf: numberedBuffer.map { .numbered(index: $0.0, text: $0.1) }
                )
                numberedBuffer.removeAll()
            }
            if !paragraph.isEmpty {
                blocks.append(.paragraph(text: paragraph.joined(separator: " ")))
                paragraph.removeAll()
            }
        }

        while index < lines.count {
            let line = lines[index]
            if line.hasPrefix("```") {
                if isInCode {
                    blocks.append(.code(language: codeLanguage, code: codeLines.joined(separator: "\n")))
                    codeLines.removeAll()
                    codeLanguage = nil
                    isInCode = false
                } else {
                    flushParagraphs()
                    isInCode = true
                    let language = String(line.dropFirst(3)).trimmingCharacters(in: .whitespaces)
                    codeLanguage = language.isEmpty ? nil : language
                }
                index += 1
                continue
            }
            if isInCode {
                codeLines.append(line)
                index += 1
                continue
            }

            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.isEmpty {
                flushParagraphs()
                index += 1
                continue
            }

            if let heading = Self.headingLevel(trimmed) {
                flushParagraphs()
                blocks.append(.heading(level: heading.0, text: heading.1))
            } else if trimmed.hasPrefix("- ") || trimmed.hasPrefix("* ") {
                flushParagraphs()
                bulletBuffer.append(String(trimmed.dropFirst(2)))
            } else if let numbered = Self.numberedItem(trimmed) {
                flushParagraphs()
                numberedBuffer.append(numbered)
            } else {
                paragraph.append(trimmed)
            }
            index += 1
        }
        if isInCode {
            blocks.append(.code(language: codeLanguage, code: codeLines.joined(separator: "\n")))
        }
        flushParagraphs()
        return blocks
    }

    private static func headingLevel(_ trimmed: String) -> (Int, String)? {
        var hashes = 0
        for character in trimmed {
            if character == "#" {
                hashes += 1
                if hashes > 4 { return nil }
            } else if character == " " {
                break
            } else {
                return nil
            }
        }
        guard hashes > 0 else { return nil }
        let text = String(trimmed.dropFirst(hashes)).trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty else { return nil }
        return (hashes, text)
    }

    private static func numberedItem(_ trimmed: String) -> (Int, String)? {
        var digits = 0
        for character in trimmed {
            if character.isNumber {
                digits += 1
            } else {
                break
            }
        }
        guard digits > 0, trimmed.count > digits else { return nil }
        let rest = trimmed.dropFirst(digits)
        guard rest.hasPrefix(". ") else { return nil }
        let number = Int(trimmed.prefix(digits)) ?? 1
        return (number, String(rest.dropFirst(2)))
    }
}

/// Block renderer with styled fenced code blocks and inline markdown text.
struct ChatMarkdownContent: View {
    @Environment(\.pipTheme) private var theme
    let text: String

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            ForEach(Array(ChatMarkdownParser.parse(text).enumerated()), id: \.offset) { _, block in
                blockView(block)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @ViewBuilder
    private func blockView(_ block: ChatMarkdownBlock) -> some View {
        switch block {
        case .heading(let level, let headingText):
            Text(inlineMarkdown(headingText))
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .padding(.top, level == 1 ? PipSpacing.withinGroup : 0)
                .textSelection(.enabled)
        case .paragraph(let paragraphText):
            Text(inlineMarkdown(paragraphText))
                .font(PipTypeRole.body.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
                .textSelection(.enabled)
        case .bullet(let bulletText):
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("•")
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Text(inlineMarkdown(bulletText))
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .textSelection(.enabled)
        case .numbered(let number, let numberedText):
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text("\(number).")
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Text(inlineMarkdown(numberedText))
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .textSelection(.enabled)
        case .code(let language, let code):
            ChatCodeBlockView(language: language, code: code)
        }
    }

    private func inlineMarkdown(_ text: String) -> AttributedString {
        if let attributed = try? AttributedString(
            markdown: text,
            options: .init(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        ) {
            return attributed
        }
        return AttributedString(text)
    }
}

// MARK: - Code block

struct ChatCodeBlockView: View {
    @Environment(\.pipTheme) private var theme
    let language: String?
    let code: String

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 6) {
                Text(languageLabel)
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Button {
                    let pasteboard = NSPasteboard.general
                    pasteboard.clearContents()
                    pasteboard.setString(code, forType: .string)
                } label: {
                    Label("Copy", systemImage: "doc.on.doc")
                        .labelStyle(.iconOnly)
                        .accessibilityLabel("Copy code")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .padding(.horizontal, PipSpacing.withinGroup)
            .padding(.vertical, 6)

            ScrollView(.horizontal, showsIndicators: false) {
                Text(code)
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .textSelection(.enabled)
                    .padding(.horizontal, PipSpacing.withinGroup)
                    .padding(.bottom, PipSpacing.withinGroup)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.panel.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(languageLabel) code block")
    }

    private var languageLabel: String {
        guard let language, !language.isEmpty else { return "code" }
        return language
    }
}
