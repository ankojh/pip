// Pip v2 · Chat·4 Tools & Policies pane.
//
// Top: the Execution Log for the active thread — every tool call with risk
// tier, approval decision, duration, full arguments JSON and full output,
// highlighting the call opened from an inline chat card. Bottom: the Tool
// Catalog with live policy pickers wired to `PUT /tools/policy`.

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
            VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                executionLog
                Divider()
                toolCatalog
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    // MARK: - Execution log

    private var executionLog: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Execution Log")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if allToolCalls.isEmpty {
                Text("No tool calls in this thread yet.")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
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

    // MARK: - Catalog & policies

    private var toolCatalog: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Tool Catalog & Approval Policies")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if store.tools.isEmpty {
                Text("No tools registered. Start the chat engine to load the catalog.")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(store.tools) { tool in
                    toolRow(tool)
                }
            }
        }
    }

    private func toolRow(_ tool: ChatToolDefinition) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: 6) {
                Text(tool.name)
                    .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                ChatRiskPill(risk: tool.riskLevel)
                Spacer(minLength: 0)
                Picker(
                    "Policy for \(tool.name)",
                    selection: Binding(
                        get: { tool.policy },
                        set: { policy in
                            Task { await store.setToolPolicy(name: tool.name, policy: policy) }
                        }
                    )
                ) {
                    ForEach(ChatToolPolicy.allCases) { policy in
                        Text(policy.title).tag(policy)
                    }
                }
                .pickerStyle(.menu)
                .frame(maxWidth: 110)
                .accessibilityLabel("Approval policy for \(tool.name)")
            }
            Text(tool.description)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            if !tool.parameters.isEmpty {
                DisclosureGroup("Parameter schema") {
                    Text(tool.parametersJSON)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                        .padding(.top, PipSpacing.withinGroup)
                }
                .font(PipTypeRole.caption.font(in: theme))
            }
        }
        .padding(PipSpacing.withinGroup)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.canvas.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Tool \(tool.name), policy \(tool.policy.title)")
    }
}

/// One execution-log card: full arguments JSON and full output, never trimmed.
struct ChatExecutionLogRow: View {
    @Environment(\.pipTheme) private var theme
    let record: ChatToolCallRecord
    let isHighlighted: Bool
    let onInspect: () -> Void

    @State private var isExpanded = false

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack(spacing: 6) {
                Text(record.toolName)
                    .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                ChatRiskPill(risk: record.riskLevel)
                Text(record.approvalStatus.title)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(statusColor)
                if let duration = record.durationMs {
                    Text(ChatTimeFormat.duration(ms: Double(duration)))
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                if record.isError {
                    Text("error")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.danger.swiftUIColor)
                }
                Spacer(minLength: 0)
                Button {
                    isExpanded.toggle()
                } label: {
                    Image(systemName: "chevron.down")
                        .rotationEffect(.degrees(isExpanded ? 180 : 0))
                        .accessibilityLabel(isExpanded ? "Collapse" : "Expand")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            }

            if isExpanded {
                VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                    if !record.arguments.isEmpty {
                        labeledMono("Arguments", record.argumentsJSON, copyable: true)
                    }
                    if !record.outputText.isEmpty {
                        labeledMono(record.isError ? "Error output" : "Output", record.outputText, copyable: true)
                    }
                }
            }
        }
        .padding(PipSpacing.withinGroup)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.canvas.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .stroke(
                    isHighlighted
                        ? theme.palette.accent.swiftUIColor
                        : theme.palette.hairline.swiftUIColor,
                    lineWidth: isHighlighted ? 2 : 1
                )
        )
        .onTapGesture {
            onInspect()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(
            "Tool \(record.toolName), \(record.approvalStatus.title)\(isHighlighted ? ", highlighted" : "")"
        )
    }

    private func labeledMono(_ label: String, _ text: String, copyable: Bool) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(label)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                if copyable {
                    Button {
                        let pasteboard = NSPasteboard.general
                        pasteboard.clearContents()
                        pasteboard.setString(text, forType: .string)
                    } label: {
                        Image(systemName: "doc.on.doc")
                            .accessibilityLabel("Copy \(label)")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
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
        case .auto, .allowOnce, .allowSession: return theme.palette.success.swiftUIColor
        }
    }
}
