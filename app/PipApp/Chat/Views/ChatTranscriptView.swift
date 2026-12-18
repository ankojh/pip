// Pip v2 · Chat·3 center transcript: quiet header, auto-scrolling message list
// with empty-state starter chips, inline approval gate and the composer.

import SwiftUI

struct ChatTranscriptView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let openWorkbench: ((L4WorkbenchTab) -> Void)?
    private let isCompactRail: Bool

    init(
        store: PipChatStore,
        openWorkbench: ((L4WorkbenchTab) -> Void)?,
        isCompactRail: Bool = false
    ) {
        self.store = store
        self.openWorkbench = openWorkbench
        self.isCompactRail = isCompactRail
    }

    var body: some View {
        VStack(spacing: 0) {
            header
            PipHairline(.horizontal)
            transcript
            if let pending = store.pendingApproval, store.activeThreadId == store.selectedThreadId {
                ChatApprovalBannerView(pending: pending) { decision in
                    Task { await store.submitApproval(toolCallId: pending.callId, decision: decision) }
                }
                .padding(.horizontal, PipSpacing.betweenControls)
                .padding(.bottom, PipSpacing.withinGroup)
            }
            if let errorMessage = store.lastError, !errorMessage.isEmpty {
                HStack(spacing: PipSpacing.withinGroup) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(theme.palette.danger.swiftUIColor)
                        .accessibilityHidden(true)
                    Text(errorMessage)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .lineLimit(3)
                        .textSelection(.enabled)
                    Spacer(minLength: 0)
                    if store.selectedModel.isEmpty {
                        Button("Settings") {
                            store.selectInspectorTab(.settings)
                        }
                        .buttonStyle(.borderless)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                    }
                    Button {
                        store.dismissError()
                    } label: {
                        Image(systemName: "xmark")
                    }
                    .buttonStyle(.borderless)
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityLabel("Dismiss error")
                }
                .padding(.horizontal, PipSpacing.betweenControls)
                .padding(.vertical, PipSpacing.withinGroup)
                .background(theme.palette.danger.swiftUIColor.opacity(0.08))
                .overlay(
                    Rectangle()
                        .fill(theme.palette.danger.swiftUIColor.opacity(0.25))
                        .frame(height: 1),
                    alignment: .top
                )
            }
            preferenceCaptureBanner
            ChatComposerView(store: store, isCompact: isCompactRail)
        }
        .background(
            isCompactRail
                ? theme.palette.panel.swiftUIColor
                : theme.palette.canvas.swiftUIColor
        )
    }

    // MARK: Header

    @ViewBuilder
    private var header: some View {
        if isCompactRail {
            compactHeader
        } else {
            fullHeader
        }
    }

    private var fullHeader: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Text(store.selectedThread?.thread.title ?? "New chat")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .lineLimit(1)

            if let ragConfig = store.selectedThread?.thread.ragConfig, ragConfig.isActive {
                let colName = store.ragCollections.first(where: { $0.id == ragConfig.collectionId })?.name ?? "RAG"
                Button {
                    store.toggleInspector(tab: .context)
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "books.vertical")
                            .font(.system(size: 10, weight: .semibold))
                            .accessibilityHidden(true)
                        Text(colName)
                            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                            .lineLimit(1)
                    }
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Capsule().fill(theme.palette.accent.swiftUIColor.opacity(0.12)))
                }
                .buttonStyle(.plain)
                .help("Pip looks things up in “\(colName)” before answering · click for details")
                .accessibilityLabel("Using documents: \(colName)")
            }

            if store.isLocalMLXActive && store.hasActiveAdapter {
                HStack(spacing: 4) {
                    Button {
                        Task { await store.toggleAdapterBaseMode() }
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: store.isAdapterBypassedToBase ? "cube" : "sparkles")
                                .font(.system(size: 10, weight: .semibold))
                                .accessibilityHidden(true)
                            Text(store.activeAdapterPillLabel)
                                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                                .lineLimit(1)
                            Text(store.isAdapterBypassedToBase ? "→ LoRA" : "→ Base")
                                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(
                                    Capsule().fill(
                                        store.isAdapterBypassedToBase
                                            ? theme.palette.accent.swiftUIColor.opacity(0.16)
                                            : theme.palette.hairline.swiftUIColor.opacity(0.6)
                                    )
                                )
                        }
                        .foregroundStyle(
                            store.isAdapterBypassedToBase
                                ? theme.palette.muted.swiftUIColor
                                : theme.palette.accent.swiftUIColor
                        )
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(
                            Capsule().fill(
                                store.isAdapterBypassedToBase
                                    ? theme.palette.panel.swiftUIColor
                                    : theme.palette.accent.swiftUIColor.opacity(0.12)
                            )
                        )
                        .overlay(
                            Capsule().stroke(
                                store.isAdapterBypassedToBase
                                    ? theme.palette.hairline.swiftUIColor
                                    : theme.palette.accent.swiftUIColor.opacity(0.35),
                                lineWidth: 1
                            )
                        )
                    }
                    .buttonStyle(.plain)
                    .disabled(store.isAdapterToggling)
                    .help(
                        store.isAdapterBypassedToBase
                            ? "Temporarily running Base model (scale 0.0×) · click to re-enable LoRA without reloading weights"
                            : "LoRA adapter active on Local MLX · click to compare against Base (scale 0.0×) in this conversation"
                    )
                    .accessibilityIdentifier("chat.header.lora-pill")
                    .accessibilityLabel(store.activeAdapterPillLabel)
                    .accessibilityHint(
                        store.isAdapterBypassedToBase
                            ? "Re-enables the LoRA adapter at its previous scale for the next turn"
                            : "Switches the next turn to Base weights (adapter scale 0.0) without reloading the model"
                    )
                }
            }

            Spacer()

            if !modelOptions.isEmpty {
                Menu {
                    Picker("Model", selection: modelSelectionBinding) {
                        ForEach(modelOptions, id: \.self) { model in
                            Text(model).tag(model)
                        }
                    }
                    .pickerStyle(.inline)
                    .labelsHidden()
                    Divider()
                    Button("Refresh models") {
                        Task { await store.refreshModels() }
                    }
                    Button("Model settings…") {
                        store.selectInspectorTab(.settings)
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "cpu")
                            .font(.system(size: 10))
                            .accessibilityHidden(true)
                        Text(store.selectedModel.isEmpty ? "Choose a model" : store.selectedModel)
                            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                            .lineLimit(1)
                    }
                }
                .menuStyle(.borderlessButton)
                .menuIndicator(.visible)
                .fixedSize()
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .help("Which AI model answers")
                .accessibilityLabel("Model")
            } else {
                Button("Choose a model") {
                    Task {
                        await store.refreshModels()
                        if store.availableModels.isEmpty {
                            store.selectInspectorTab(.settings)
                        }
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Look for models on this Mac, or open Settings (⌘4)")
                .accessibilityLabel("Select Model")
            }
        }
        .padding(.horizontal, PipSpacing.betweenControls + 4)
        .padding(.vertical, 10)
    }

    private var compactHeader: some View {
        HStack(spacing: 6) {
            Text(store.selectedThread?.thread.title ?? "Chat")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .lineLimit(1)

            Spacer(minLength: 0)

            if !modelOptions.isEmpty {
                Picker("Model", selection: modelSelectionBinding) {
                    if store.selectedModel.isEmpty {
                        Text("Model…").tag("")
                    }
                    ForEach(modelOptions, id: \.self) { model in
                        Text(model).tag(model)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(maxWidth: 120)
                .accessibilityLabel("Model")
            } else {
                Button("Model…") {
                    Task {
                        await store.refreshModels()
                        if store.availableModels.isEmpty {
                            store.selectInspectorTab(.settings)
                        }
                    }
                }
                .buttonStyle(.bordered)
                .controlSize(.mini)
                .help("Look for models on this Mac, or open Settings (⌘4)")
                .accessibilityLabel("Select Model")
            }

            Button {
                Task { await store.createThread() }
            } label: {
                Image(systemName: "square.and.pencil")
                    .font(.system(size: 12))
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("New Chat (⌘N)")
            .accessibilityLabel("New Chat")

            Button {
                store.closeLabs()
            } label: {
                Image(systemName: "arrow.up.left.and.arrow.down.right")
                    .font(.system(size: 11))
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("Back to the full chat")
            .accessibilityLabel("Expand Chat")
        }
        .padding(.horizontal, PipSpacing.drawerHorizontal)
        .padding(.vertical, PipSpacing.barVertical)
    }

    private var modelSelectionBinding: Binding<String> {
        Binding(
            get: { store.selectedModel },
            set: { newModel in
                guard newModel != store.selectedModel else { return }
                store.selectedModel = newModel
                Task { await store.selectModel(newModel) }
            }
        )
    }

    private var modelOptions: [String] {
        ChatModelPickerOptions.options(available: store.availableModels, selected: store.selectedModel)
    }

    // MARK: Transcript

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 0) {
                    if turns.isEmpty && liveTurn == nil {
                        ChatEmptyStateView(
                            workspacePath: store.workspacePath,
                            modelLabel: store.selectedModel,
                            isCompact: isCompactRail,
                            onStarter: { prompt in
                                store.composerDraft = prompt
                            }
                        )
                    } else {
                        ForEach(turns) { turn in
                            ChatTurnView(
                                turn: turn,
                                isLive: false,
                                onInspectReasoning: { turnId in
                                    store.inspectTurn(turnId, tab: .reasoning)
                                },
                                onInspectTool: { callId in
                                    store.inspectToolCall(callId)
                                },
                                onFork: {
                                    Task { await store.forkThread(fromTurnId: turn.id) }
                                },
                                onInspectInternals: turn.isUser ? nil : {
                                    store.inspectInInternals(turnId: turn.id)
                                },
                                preferenceCapture: turn.isUser
                                    ? nil
                                    : preferenceCapture(for: turn.id),
                                onLearn: { turnId in
                                    store.inspectTurn(turnId, tab: .learn)
                                },
                                onOpenContext: {
                                    store.selectInspectorTab(.context)
                                }
                            )
                        }
                        if let live = liveTurn {
                            ChatTurnView(
                                turn: live,
                                isLive: true,
                                onInspectReasoning: { _ in
                                    store.toggleInspector(tab: .reasoning)
                                },
                                onInspectTool: { callId in
                                    store.inspectToolCall(callId)
                                },
                                onFork: {}
                            )
                            .id("live-turn")
                        }
                        Color.clear
                            .frame(height: 1)
                            .id("bottom-anchor")
                    }
                }
                .frame(maxWidth: isCompactRail ? .infinity : 740, alignment: .leading)
                .frame(maxWidth: .infinity, alignment: .center)
                .padding(.vertical, isCompactRail ? PipSpacing.withinGroup : PipSpacing.betweenControls)
            }
            .onChange(of: scrollToken) { _, _ in
                if let animation = theme.animation(.standard, running: true) {
                    withAnimation(animation) {
                        proxy.scrollTo("bottom-anchor", anchor: .bottom)
                    }
                } else {
                    proxy.scrollTo("bottom-anchor", anchor: .bottom)
                }
            }
        }
    }

    private var turns: [ChatTurn] {
        store.selectedThread?.turns ?? []
    }

    /// P4·1: the pending candidate hint and the engine's capture verdict.
    @ViewBuilder
    private var preferenceCaptureBanner: some View {
        if let message = store.preferenceStatusMessage {
            HStack(spacing: PipSpacing.withinGroup) {
                Image(
                    systemName: store.preferenceStatusIsError
                        ? "exclamationmark.triangle.fill"
                        : "checkmark.seal.fill"
                )
                .foregroundStyle(
                    store.preferenceStatusIsError
                        ? theme.palette.danger.swiftUIColor
                        : theme.palette.accent.swiftUIColor
                )
                .accessibilityHidden(true)
                Text(message)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .lineLimit(3)
                    .textSelection(.enabled)
                Spacer(minLength: 0)
                if !store.preferenceStatusIsError {
                    Button("Open in Labs") {
                        store.openLabs(.llm)
                    }
                    .buttonStyle(.borderless)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .accessibilityIdentifier("chat.preference.open-dpo-lab")
                }
                Button {
                    store.dismissPreferenceStatus()
                } label: {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel("Dismiss preference pair message")
            }
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.vertical, PipSpacing.withinGroup)
            .background(theme.palette.panel.swiftUIColor)
            .accessibilityIdentifier("chat.preference.status")
        } else if let candidate = store.preferenceCandidateSummary {
            HStack(spacing: PipSpacing.withinGroup) {
                Image(systemName: "a.square.fill")
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Comparing: “\(candidate)” is answer A. Open ••• on another answer to pick the better one.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .lineLimit(2)
                Spacer(minLength: 0)
                Button {
                    store.clearPreferenceCandidate()
                } label: {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel("Clear preference candidate")
            }
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.vertical, PipSpacing.withinGroup)
            .background(theme.palette.panel.swiftUIColor)
            .accessibilityIdentifier("chat.preference.candidate")
        }
    }

    /// P4·1: "Save as Preference Pair" → "Prefer A / Prefer B" on a second turn.
    private func preferenceCapture(for turnId: String) -> ChatPreferenceCaptureAction {
        let candidate = store.preferenceCandidateTurnId
        return ChatPreferenceCaptureAction(
            isCandidate: candidate == turnId,
            hasOtherCandidate: candidate != nil && candidate != turnId,
            isBusy: store.dpoStore.isCapturing,
            onToggleCandidate: {
                store.togglePreferenceCandidate(turnId: turnId)
            },
            onPreferCandidate: {
                guard let candidate else { return }
                Task {
                    await store.savePreferencePair(
                        chosenTurnId: candidate,
                        rejectedTurnId: turnId
                    )
                }
            },
            onPreferThis: {
                guard let candidate else { return }
                Task {
                    await store.savePreferencePair(
                        chosenTurnId: turnId,
                        rejectedTurnId: candidate
                    )
                }
            }
        )
    }

    private var liveTurn: ChatTurn? {
        guard let threadId = store.selectedThreadId else { return nil }
        return store.activeTurns[threadId]
    }

    /// Changes whenever the transcript grows so auto-scroll tracks the newest text.
    private var scrollToken: String {
        let contentLength = (store.selectedThread?.turns.last?.content.count ?? 0)
            + store.streamingContent.count
            + store.streamingToolCalls.count
            + store.streamingRagCitations.count
            + (store.pendingApproval == nil ? 0 : 1)
        return "\(contentLength)-\(store.isStreaming)"
    }
}

// MARK: - Empty state

struct ChatEmptyStateView: View {
    @Environment(\.pipTheme) private var theme
    let workspacePath: String
    let modelLabel: String
    var isCompact: Bool = false
    let onStarter: (String) -> Void

    var body: some View {
        VStack(spacing: isCompact ? PipSpacing.betweenControls : PipSpacing.betweenSections) {
            Spacer(minLength: isCompact ? 16 : 40)
            Image(systemName: "sparkles")
                .font(.system(size: isCompact ? 22 : 34))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            VStack(spacing: isCompact ? 4 : PipSpacing.withinGroup) {
                Text(isCompact ? "Chat" : "What can I help with?")
                    .font(
                        (isCompact ? PipTypeRole.body : PipTypeRole.title)
                            .font(in: theme, weight: .semibold)
                    )
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(summaryLabel)
                    .font((isCompact ? PipTypeRole.caption : PipTypeRole.metadata).font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .multilineTextAlignment(.center)
            }
            VStack(spacing: PipSpacing.withinGroup) {
                ForEach(visibleStarters, id: \.self) { prompt in
                    Button {
                        onStarter(prompt)
                    } label: {
                        Text(prompt)
                            .font((isCompact ? PipTypeRole.caption : PipTypeRole.metadata).font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                            .multilineTextAlignment(isCompact ? .leading : .center)
                            .padding(.horizontal, isCompact ? PipSpacing.drawerHorizontal : PipSpacing.betweenControls)
                            .padding(.vertical, isCompact ? 6 : PipSpacing.withinGroup)
                            .frame(
                                maxWidth: isCompact ? .infinity : 360,
                                alignment: isCompact ? .leading : .center
                            )
                            .background(
                                isCompact
                                    ? theme.palette.canvas.swiftUIColor
                                    : theme.palette.panel.swiftUIColor
                            )
                            .clipShape(
                                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                                    .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                            )
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(prompt)
                }
            }
            Spacer(minLength: isCompact ? 16 : 40)
        }
        .frame(maxWidth: .infinity)
        .padding(isCompact ? PipSpacing.drawerHorizontal : PipSpacing.betweenSections)
    }

    private var visibleStarters: [String] {
        isCompact ? Array(starterPrompts.prefix(2)) : starterPrompts
    }

    private var summaryLabel: String {
        var parts: [String] = []
        if !workspacePath.isEmpty {
            parts.append("Pip can look at files in “\((workspacePath as NSString).lastPathComponent)” when you ask.")
        }
        if !modelLabel.isEmpty {
            parts.append("Answering with \(modelLabel), right here on your Mac.")
        }
        return parts.isEmpty ? "Ask anything. Everything stays on this Mac." : parts.joined(separator: "\n")
    }

    private var starterPrompts: [String] {
        [
            "What's in this folder?",
            "Explain how this project fits together",
            "Find the cause of a bug and suggest a fix",
            "Help me write something",
        ]
    }
}
