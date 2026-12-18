// Pip · "This chat" live controls.
//
// Every control here applies to the very next message without a Save button:
// model, how hard to think (remembered per chat), instructions for this chat
// (auto-saved after a short pause), and creativity / length / step budget.
// Shown at the top of Details → Settings and inside Labs' "Chat controls"
// popover, so tuning from a lab reflects in the chat immediately.

import SwiftUI

/// Debounce + dirty-state rules for the auto-saved instructions editor.
/// Pure and unit-tested in `PipChatPlainLanguageTests`.
public enum ChatInstructionsAutosave {
    public enum Status: Equatable {
        case saved
        case editing
        case saving
        case failed
    }

    public static let debounceNanoseconds: UInt64 = 700_000_000

    /// Whether `draft` differs from what the chat currently stores, ignoring
    /// leading/trailing whitespace the user is still typing.
    public static func isDirty(draft: String, stored: String) -> Bool {
        draft.trimmingCharacters(in: .whitespacesAndNewlines)
            != stored.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func label(_ status: Status) -> String {
        switch status {
        case .saved: return "Saved"
        case .editing: return "Editing…"
        case .saving: return "Saving…"
        case .failed: return "Couldn't save"
        }
    }
}

struct ChatLiveSettingsSection: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let showsHeader: Bool

    @State private var instructionsDraft = ""
    @State private var instructionsStatus: ChatInstructionsAutosave.Status = .saved
    @State private var saveTask: Task<Void, Never>?
    @State private var temperatureDraft: Double?

    init(store: PipChatStore, showsHeader: Bool = true) {
        self.store = store
        self.showsHeader = showsHeader
    }

    private var storedInstructions: String {
        store.selectedThread?.thread.systemPrompt ?? ""
    }

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            if showsHeader {
                ChatSectionHeader(
                    title: "This chat",
                    subtitle: "Changes apply to your next message — no need to save."
                )
            }
            modelRow
            thinkRow
            instructionsEditor
            creativityRow
            ChatTechnicalFold(title: "More controls") {
                moreControls
            }
        }
        .onAppear { syncInstructions() }
        .onChange(of: store.selectedThreadId) { _, _ in
            saveTask?.cancel()
            syncInstructions()
        }
        .onChange(of: storedInstructions) { _, _ in
            if instructionsStatus == .saved || instructionsStatus == .saving {
                syncInstructions()
            }
        }
        .onDisappear { flushInstructions() }
    }

    // MARK: Model

    private var modelRow: some View {
        controlRow("Model", help: "Which AI model answers. Applies to every chat.") {
            let options = ChatModelPickerOptions.options(
                available: store.availableModels,
                selected: store.selectedModel
            )
            if options.isEmpty {
                Button("Find models") {
                    Task { await store.refreshModels() }
                }
                .controlSize(.small)
            } else {
                Picker(
                    "Model",
                    selection: Binding(
                        get: { store.selectedModel },
                        set: { model in
                            guard model != store.selectedModel else { return }
                            store.selectedModel = model
                            Task { await store.selectModel(model) }
                        }
                    )
                ) {
                    if store.selectedModel.isEmpty {
                        Text("Choose…").tag("")
                    }
                    ForEach(options, id: \.self) { model in
                        Text(model).tag(model)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(maxWidth: 220)
            }
        }
    }

    // MARK: Think

    private var thinkRow: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Think before answering")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer()
                Text(ChatPlainLanguage.thinkExplanation(store.reasoningEffort))
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            Picker(
                "Think before answering",
                selection: Binding(
                    get: { store.reasoningEffort },
                    set: { effort in Task { await store.setReasoningEffort(effort) } }
                )
            ) {
                ForEach(ChatReasoningEffort.allCases) { effort in
                    Text(ChatPlainLanguage.thinkTitle(effort)).tag(effort)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Think before answering")
            Text("Some models can reason privately before replying. More thinking is slower but helps on hard questions; models without a thinking mode may ignore this. (Technical name: reasoning effort.)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: Instructions

    private var instructionsEditor: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Instructions for this chat")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer()
                if store.selectedThreadId != nil {
                    Text(ChatInstructionsAutosave.label(instructionsStatus))
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(
                            instructionsStatus == .failed
                                ? theme.palette.danger.swiftUIColor
                                : theme.palette.muted.swiftUIColor
                        )
                        .accessibilityLabel("Instructions \(ChatInstructionsAutosave.label(instructionsStatus))")
                }
            }
            ZStack(alignment: .topLeading) {
                if instructionsDraft.isEmpty {
                    Text(placeholder)
                        .font(PipTypeRole.metadata.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor.opacity(0.8))
                        .padding(.horizontal, 11)
                        .padding(.vertical, 9)
                        .allowsHitTesting(false)
                }
                TextEditor(text: $instructionsDraft)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .scrollContentBackground(.hidden)
                    .padding(6)
                    .frame(minHeight: 72, maxHeight: 160)
                    .disabled(store.selectedThreadId == nil)
                    .accessibilityLabel("Instructions for this chat")
                    .onChange(of: instructionsDraft) { _, _ in scheduleSave() }
            }
            .background(theme.palette.canvas.swiftUIColor)
            .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
            )
            Text(instructionsFootnote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var placeholder: String {
        if store.selectedThreadId == nil { return "Start a chat to give it instructions." }
        let fallback = store.runtimeConfig?.systemPrompt ?? ""
        return fallback.isEmpty
            ? "e.g. “Explain things simply and keep answers short.”"
            : fallback
    }

    private var instructionsFootnote: String {
        let fallback = store.runtimeConfig?.systemPrompt ?? ""
        if fallback.isEmpty {
            return "Pip reads these before every message in this chat."
        }
        return "Pip reads these before every message in this chat. Leave empty to use the default instructions (shown faded)."
    }

    private func syncInstructions() {
        instructionsDraft = storedInstructions
        instructionsStatus = .saved
    }

    private func scheduleSave() {
        guard store.selectedThreadId != nil else { return }
        guard ChatInstructionsAutosave.isDirty(draft: instructionsDraft, stored: storedInstructions) else {
            if instructionsStatus == .editing { instructionsStatus = .saved }
            return
        }
        instructionsStatus = .editing
        saveTask?.cancel()
        saveTask = Task { @MainActor in
            try? await Task.sleep(nanoseconds: ChatInstructionsAutosave.debounceNanoseconds)
            guard !Task.isCancelled else { return }
            await save()
        }
    }

    private func flushInstructions() {
        saveTask?.cancel()
        guard store.selectedThreadId != nil,
              ChatInstructionsAutosave.isDirty(draft: instructionsDraft, stored: storedInstructions) else { return }
        Task { @MainActor in await save() }
    }

    @MainActor
    private func save() async {
        instructionsStatus = .saving
        let text = instructionsDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let ok = await store.updateSelectedThreadInstructions(text)
        instructionsStatus = ok ? .saved : .failed
    }

    // MARK: Creativity & more

    private var creativityRow: some View {
        let value = temperatureDraft ?? store.runtimeConfig?.temperature ?? 0.7
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Creativity")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer()
                Text("\(ChatPlainLanguage.creativityTitle(value)) · \(String(format: "%.2f", value))")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            Slider(
                value: Binding(
                    get: { temperatureDraft ?? store.runtimeConfig?.temperature ?? 0.7 },
                    set: { temperatureDraft = $0 }
                ),
                in: 0.0...2.0,
                step: 0.05,
                label: { Text("Creativity") },
                minimumValueLabel: { Text("Precise").font(PipTypeRole.caption.font(in: theme)) },
                maximumValueLabel: { Text("Wild").font(PipTypeRole.caption.font(in: theme)) },
                onEditingChanged: { editing in
                    guard !editing, let committed = temperatureDraft else { return }
                    Task {
                        await store.updateGeneration { $0.temperature = committed }
                        temperatureDraft = nil
                    }
                }
            )
            .labelsHidden()
            .disabled(store.runtimeConfig == nil)
            .accessibilityLabel("Creativity (temperature)")
            Text("How adventurous the wording is. Low = focused and consistent; high = more varied, sometimes odd. Applies to every chat. (Technical name: temperature.)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    @ViewBuilder
    private var moreControls: some View {
        if let config = store.runtimeConfig {
            stepperRow(
                "Longest reply",
                help: "The most Pip will write in one reply. A token is about ¾ of a word. (Max output tokens.)",
                value: config.maxTokens,
                range: 256...131_072,
                step: 256,
                unit: "tokens"
            ) { newValue in
                Task { await store.updateGeneration { $0.maxTokens = newValue } }
            }
            stepperRow(
                "Most actions per reply",
                help: "How many times Pip may use actions (read a file, search…) before it must answer. (Max agent steps.)",
                value: config.maxSteps,
                range: 1...30,
                step: 1,
                unit: "steps"
            ) { newValue in
                Task { await store.updateGeneration { $0.maxSteps = newValue } }
            }
            VStack(alignment: .leading, spacing: 2) {
                HStack {
                    Text("Word choice range (top-p)")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Spacer()
                    Text(String(format: "%.2f", config.topP))
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                }
                Stepper(
                    value: Binding(
                        get: { config.topP },
                        set: { newValue in
                            let clamped = (min(1.0, max(0.1, newValue)) * 100).rounded() / 100
                            Task { await store.updateGeneration { $0.topP = clamped } }
                        }
                    ),
                    in: 0.1...1.0,
                    step: 0.05
                ) { EmptyView() }
                .labelsHidden()
                .controlSize(.small)
                Text("Pip only picks from the most likely next words that together add up to this share. Lower = safer, more predictable wording. Most people leave it alone.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text("These apply to every chat.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        } else {
            Text("Connect the chat engine to change these.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private func stepperRow(
        _ label: String,
        help: String,
        value: Int,
        range: ClosedRange<Int>,
        step: Int,
        unit: String,
        onChange: @escaping (Int) -> Void
    ) -> some View {
        VStack(alignment: .leading, spacing: 2) {
        HStack {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Spacer()
            Stepper(
                value: Binding(get: { value }, set: { onChange(min(range.upperBound, max(range.lowerBound, $0))) }),
                in: range,
                step: step
            ) {
                Text("\(value.formatted()) \(unit)")
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            .controlSize(.small)
            .accessibilityLabel(label)
        }
            Text(help)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private func controlRow<Control: View>(
        _ label: String,
        help: String,
        @ViewBuilder control: () -> Control
    ) -> some View {
        HStack {
            Text(label)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .help(help)
            Spacer()
            control()
        }
    }
}
