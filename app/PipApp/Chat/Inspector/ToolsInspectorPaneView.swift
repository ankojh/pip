// Pip · Details → Actions.
//
// Top: everything Pip did in the selected chat — each action in plain words
// with its outcome, duration, and (on expand) exactly what it asked for and
// what came back, highlighting the action opened from an inline chat card.
// Bottom: what Pip is allowed to do, with live permission pickers wired to
// `PUT /tools/policy` (Allowed / Ask me first / Off). Tool ids, descriptions
// and parameter schemas sit in a "Technical details" fold.

import AppKit
import SwiftUI

struct ToolsInspectorPaneView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore

    init(store: PipChatStore) {
        self.store = store
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
                executionLog
                permissions
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    // MARK: - What Pip did

    private var executionLog: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            ChatSectionHeader(
                title: "What Pip did in this chat",
                subtitle: allToolCalls.isEmpty
                    ? "Nothing yet. When Pip reads, searches or changes something, it shows up here."
                    : nil
            )
            ForEach(allToolCalls) { record in
                ChatExecutionLogRow(
                    record: record,
                    isHighlighted: store.inspectedToolCallId == record.callId,
                    onInspect: {
                        store.inspectedToolCallId = record.callId
                    }
                )
            }
        }
    }

    /// Completed tool calls across the selected thread, plus any in-flight
    /// calls of the active run when it belongs to the selected thread.
    private var allToolCalls: [ChatToolCallRecord] {
        var calls = (store.selectedThread?.turns ?? []).flatMap(\.toolCalls)
        if store.activeThreadId == store.selectedThreadId {
            calls.append(contentsOf: store.streamingToolCalls)
        }
        return calls
    }

    // MARK: - What Pip may do

    private var permissions: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            ChatSectionHeader(
                title: "What Pip is allowed to do",
                subtitle: "Changes apply to every chat, starting with the next message. "
                    + "“Ask me first” shows you the exact action before it runs."
            )
            if store.tools.isEmpty {
                Text("Start the chat engine to see Pip's actions.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                VStack(spacing: 0) {
                    ForEach(Array(store.tools.enumerated()), id: \.element.id) { index, tool in
                        if index > 0 { PipHairline(.horizontal) }
                        permissionRow(tool)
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
                ChatTechnicalFold(title: "Technical details") {
                    ForEach(store.tools) { tool in
                        VStack(alignment: .leading, spacing: 2) {
                            Text(tool.name)
                                .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                                .foregroundStyle(theme.palette.ink.swiftUIColor)
                            Text(tool.description)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                                .fixedSize(horizontal: false, vertical: true)
                            if !tool.parameters.isEmpty {
                                Text(tool.parametersJSON)
                                    .font(PipTypeRole.monospaced.font(in: theme))
                                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                                    .textSelection(.enabled)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                        }
                    }
                }
            }
        }
    }

    private func permissionRow(_ tool: ChatToolDefinition) -> some View {
        HStack(spacing: 10) {
            Image(systemName: ChatPlainLanguage.actionSymbol(tool.riskLevel))
                .font(.system(size: 12))
                .frame(width: 18)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text(ChatPlainLanguage.actionTitle(tool.name))
                    .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                    .foregroundStyle(
                        tool.policy == .disabled
                            ? theme.palette.muted.swiftUIColor
                            : theme.palette.ink.swiftUIColor
                    )
                Text(ChatPlainLanguage.riskExplanation(tool.riskLevel))
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            Spacer(minLength: 0)
            Picker(
                "Permission for \(ChatPlainLanguage.actionTitle(tool.name))",
                selection: Binding(
                    get: { tool.policy },
                    set: { policy in
                        Task { await store.setToolPolicy(name: tool.name, policy: policy) }
                    }
                )
            ) {
                ForEach(ChatToolPolicy.allCases) { policy in
                    Text(ChatPlainLanguage.permissionTitle(policy)).tag(policy)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .fixedSize()
            .accessibilityLabel("Permission for \(ChatPlainLanguage.actionTitle(tool.name))")
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .help("\(tool.name): \(tool.description)")
        .accessibilityElement(children: .contain)
    }
}

/// One action Pip took: plain title + target, outcome and duration; expands to
/// the full request and full result (never trimmed).
struct ChatExecutionLogRow: View {
    @Environment(\.pipTheme) private var theme
    let record: ChatToolCallRecord
    let isHighlighted: Bool
    let onInspect: () -> Void

    @State private var isExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Button {
                isExpanded.toggle()
                onInspect()
            } label: {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Image(systemName: ChatPlainLanguage.actionSymbol(record.riskLevel))
                        .font(.system(size: 11))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 1) {
                        Text(ChatPlainLanguage.actionDoneTitle(record.toolName))
                            .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        if let target = ChatPlainLanguage.actionTarget(record.arguments) {
                            Text(target)
                                .font(PipTypeRole.monospaced.font(in: theme))
                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                                .lineLimit(1)
                                .truncationMode(.middle)
                        }
                    }
                    Spacer(minLength: 0)
                    VStack(alignment: .trailing, spacing: 1) {
                        Text(ChatPlainLanguage.outcomeTitle(record.approvalStatus, isError: record.isError))
                            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                            .foregroundStyle(statusColor)
                        if let duration = record.durationMs {
                            Text(ChatTimeFormat.duration(ms: Double(duration)))
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                        }
                    }
                    Image(systemName: "chevron.down")
                        .font(.system(size: 9, weight: .semibold))
                        .rotationEffect(.degrees(isExpanded ? 180 : 0))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .accessibilityHidden(true)
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(
                "\(ChatPlainLanguage.actionDoneTitle(record.toolName)), "
                    + ChatPlainLanguage.outcomeTitle(record.approvalStatus, isError: record.isError)
                    + (isExpanded ? ", expanded" : "")
            )

            if isExpanded {
                VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                    if !record.arguments.isEmpty {
                        labeledMono("What it asked for", record.argumentsJSON)
                    }
                    if !record.outputText.isEmpty {
                        labeledMono(record.isError ? "What went wrong" : "What came back", record.outputText)
                    }
                    Text(record.toolName)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .fill(theme.palette.canvas.swiftUIColor)
        )
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(
                    isHighlighted
                        ? theme.palette.accent.swiftUIColor
                        : theme.palette.hairline.swiftUIColor,
                    lineWidth: isHighlighted ? 1.5 : 1
                )
        )
        .onAppear {
            if isHighlighted { isExpanded = true }
        }
        .accessibilityElement(children: .contain)
    }

    private func labeledMono(_ label: String, _ text: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Button {
                    let pasteboard = NSPasteboard.general
                    pasteboard.clearContents()
                    pasteboard.setString(text, forType: .string)
                } label: {
                    Image(systemName: "doc.on.doc")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .help("Copy")
                .accessibilityLabel("Copy \(label)")
            }
            Text(text)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
        }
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
