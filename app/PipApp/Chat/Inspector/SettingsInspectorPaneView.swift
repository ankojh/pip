// Pip · Details → Settings.
//
// "This chat" (live, no Save: model, thinking, per-chat instructions,
// creativity and limits) comes first. "App setup" below keeps a draft with
// Save / Reset: appearance, where models run (provider preset, base URL with
// explicit remote opt-in), Keychain-only API key (never shown after saving,
// never written to SQLite), default model and default instructions. Saving
// the draft never reverts live edits (`ChatSettingsDraftMerge`). The pure
// `ChatSettingsValidation` rules are unit-tested in `PipChatInspectorTests`.

import SwiftUI

// MARK: - Pure validation (unit-tested)

public struct ChatSettingsValidation {
    public struct Result: Equatable {
        public let problems: [String]

        public init(problems: [String]) {
            self.problems = problems
        }

        public var isValid: Bool { problems.isEmpty }
    }

    public static func validate(_ config: ChatRuntimeConfig) -> Result {
        var problems: [String] = []
        if config.providerPreset.isLocalMLX {
            if !config.baseUrl.isEmpty
                && config.baseUrl != ChatProviderPreset.mlxLocal.defaultBaseURL
                && !config.baseUrl.hasPrefix("mlx://")
            {
                problems.append("Local MLX uses mlx://local and does not take an HTTP URL.")
            }
            if config.allowRemote {
                problems.append(
                    "Local MLX runs strictly on this Mac and cannot enable a remote endpoint."
                )
            }
        } else {
            let url = config.resolvedBaseURL
            if !(url.hasPrefix("http://") || url.hasPrefix("https://")) {
                problems.append("Base URL must use http:// or https://.")
            }
            if config.providerPreset.isRemote {
                if !config.allowRemote {
                    problems.append(
                        "The Remote provider requires the explicit “Allow Remote Endpoint” opt-in."
                    )
                }
                if !url.hasPrefix("https://") {
                    problems.append("Remote endpoints must use https://.")
                }
            }
        }
        if config.temperature < 0.0 || config.temperature > 2.0 {
            problems.append("Temperature must be within 0.0–2.0.")
        }
        if config.topP < 0.1 || config.topP > 1.0 {
            problems.append("Top-P must be within 0.1–1.0.")
        }
        if config.maxTokens < 1 || config.maxTokens > 131_072 {
            problems.append("Max output tokens must be within 1–131072.")
        }
        if config.maxSteps < 1 || config.maxSteps > 30 {
            problems.append("Max agent steps must be within 1–30.")
        }
        return Result(problems: problems)
    }
}

/// Keeps an App-setup draft in step with live edits made elsewhere ("This
/// chat", Labs chat controls) without discarding unsaved app-setup edits.
public enum ChatSettingsDraftMerge {
    /// Copy the fields the live controls own from `live` into `draft`.
    public static func adoptingLiveFields(
        _ draft: ChatRuntimeConfig,
        from live: ChatRuntimeConfig
    ) -> ChatRuntimeConfig {
        var merged = draft
        merged.temperature = live.temperature
        merged.topP = live.topP
        merged.maxTokens = live.maxTokens
        merged.maxSteps = live.maxSteps
        merged.toolPolicies = live.toolPolicies
        merged.adapterPath = live.adapterPath
        merged.adapterScale = live.adapterScale
        return merged
    }

    /// The draft to show after the engine config moved from `previous` to
    /// `incoming`: follow it wholesale when the draft had no pending edits,
    /// otherwise keep the edits and adopt only the live-owned fields.
    public static func merge(
        draft: ChatRuntimeConfig,
        previous: ChatRuntimeConfig?,
        incoming: ChatRuntimeConfig
    ) -> ChatRuntimeConfig {
        if let previous, draft != previous {
            return adoptingLiveFields(draft, from: incoming)
        }
        return incoming
    }
}

/// Builds a Picker option list guaranteed to contain any non-empty current
/// selection so SwiftUI never logs an invalid untagged Picker selection.
public enum ChatModelPickerOptions {
    public static func options(available: [String], selected: String) -> [String] {
        var result = available
        if !selected.isEmpty && !result.contains(selected) {
            result.insert(selected, at: 0)
        }
        return result
    }
}

// MARK: - View

struct SettingsInspectorPaneView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    @AppStorage(PipThemeStorageKeys.colorSchemePreset)
    private var themePresetRawValue: String = PipColorSchemePreset.defaultPreset.rawValue
    @AppStorage(PipThemeStorageKeys.appearancePreference)
    private var appearanceRawValue: String = PipAppearancePreference.defaultPreference.rawValue
    @State private var draft: ChatRuntimeConfig
    @State private var draftModels: [String]
    @State private var apiKeyDraft = ""
    @State private var problems: [String] = []
    @State private var modelRefreshError: String?
    @State private var savedFlash = false
    /// Live slider value while dragging; committed to the daemon once on release.
    @State private var adapterScaleDraft: Double?

    init(store: PipChatStore) {
        self.store = store
        _draft = State(initialValue: store.runtimeConfig ?? ChatRuntimeConfig())
        _draftModels = State(initialValue: store.availableModels)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                ChatLiveSettingsSection(store: store)
                PipHairline()
                ChatSectionHeader(
                    title: "App setup",
                    subtitle: "Where models run, how Pip looks, and defaults for new chats. Press Save to apply."
                )
                appearanceSection
                providerSection
                if !draft.providerPreset.isLocalMLX {
                    apiKeySection
                }
                modelSection
                systemPromptSection
                if !problems.isEmpty {
                    problemList
                }
                saveRow
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
        .onChange(of: store.runtimeConfig) { oldValue, newValue in
            if let newValue, !savedFlash {
                draft = ChatSettingsDraftMerge.merge(draft: draft, previous: oldValue, incoming: newValue)
                draftModels = store.availableModels
            }
            savedFlash = false
        }
        .onChange(of: store.availableModels) { newModels in
            if draft.providerPreset == store.runtimeConfig?.providerPreset {
                draftModels = newModels
            }
        }
        .task {
            store.refreshAPIKeyStatus()
            if draftModels.isEmpty {
                await refreshDraftModels(silent: true)
            }
        }
    }

    // MARK: Appearance

    private var selectedThemePreset: PipColorSchemePreset {
        PipColorSchemePreset(rawValue: themePresetRawValue) ?? .defaultPreset
    }

    private var appearanceSelection: Binding<PipAppearancePreference> {
        Binding(
            get: { PipAppearancePreference(rawValue: appearanceRawValue) ?? .defaultPreference },
            set: { appearanceRawValue = $0.rawValue }
        )
    }

    private var appearanceSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            sectionTitle("Appearance")

            Picker("Appearance mode", selection: appearanceSelection) {
                ForEach(PipAppearancePreference.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Appearance mode")

            LazyVGrid(
                columns: [
                    GridItem(.flexible(minimum: 110), spacing: 8),
                    GridItem(.flexible(minimum: 110), spacing: 8)
                ],
                spacing: 8
            ) {
                ForEach(PipColorSchemePreset.allCases) { preset in
                    themePresetSwatch(preset)
                }
            }
        }
    }

    private func themePresetSwatch(_ preset: PipColorSchemePreset) -> some View {
        let previewPalette = PipPaletteTokens.resolve(theme.appearance, preset: preset)
        let isSelected = selectedThemePreset == preset
        return Button {
            themePresetRawValue = preset.rawValue
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 4) {
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                        .fill(previewPalette.canvas.swiftUIColor)
                        .frame(height: 14)
                        .overlay(
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .stroke(previewPalette.hairline.swiftUIColor, lineWidth: 1)
                        )
                    RoundedRectangle(cornerRadius: 3, style: .continuous)
                        .fill(previewPalette.panel.swiftUIColor)
                        .frame(height: 14)
                        .overlay(
                            RoundedRectangle(cornerRadius: 3, style: .continuous)
                                .stroke(previewPalette.hairline.swiftUIColor, lineWidth: 1)
                        )
                    Circle()
                        .fill(previewPalette.accent.swiftUIColor)
                        .frame(width: 11, height: 11)
                }

                VStack(alignment: .leading, spacing: 1) {
                    Text(preset.title)
                        .font(PipTypeRole.metadata.font(in: theme, weight: isSelected ? .semibold : .medium))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .lineLimit(1)
                    Text(preset.subtitle)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(1)
                }
            }
            .padding(8)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .fill(
                        isSelected
                            ? theme.palette.accent.swiftUIColor.opacity(0.08)
                            : theme.palette.canvas.swiftUIColor
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .stroke(
                        isSelected
                            ? theme.palette.accent.swiftUIColor
                            : theme.palette.hairline.swiftUIColor,
                        lineWidth: isSelected ? 1.5 : 1
                    )
            )
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel("\(preset.title) color scheme, \(preset.subtitle)")
        .accessibilityAddTraits(isSelected ? .isSelected : [])
    }

    // MARK: Provider

    private var providerSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            sectionTitle("Where models run")
            Text("Pip doesn't include an AI model itself. It talks to a program that runs one — usually on this Mac.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            Picker("Provider preset", selection: $draft.providerPreset) {
                ForEach(ChatProviderPreset.allCases) { preset in
                    Text(preset.title).tag(preset)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .onChange(of: draft.providerPreset) { newValue in
                modelRefreshError = nil
                if newValue != store.runtimeConfig?.providerPreset {
                    draftModels = []
                    draft.defaultModel = ""
                } else {
                    draftModels = store.availableModels
                }
                if newValue.isLocalMLX {
                    draft.baseUrl = newValue.defaultBaseURL
                    draft.allowRemote = false
                    Task {
                        await refreshDraftModels(silent: true)
                    }
                    return
                }
                // Follow the preset's default URL only while the user has not
                // typed a custom one.
                let isPresetDefault = ChatProviderPreset.allCases.contains {
                    $0.defaultBaseURL == draft.baseUrl
                }
                if isPresetDefault || draft.baseUrl.isEmpty {
                    draft.baseUrl = newValue.defaultBaseURL
                }
                if !newValue.isRemote {
                    Task {
                        await refreshDraftModels(silent: true)
                    }
                }
            }

            Text(ChatPlainLanguage.providerExplanation(draft.providerPreset))
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(
                    draft.providerPreset.isRemote
                        ? theme.palette.warning.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
                .fixedSize(horizontal: false, vertical: true)

            if draft.providerPreset.isLocalMLX {
                localMlxAdapterCard
            } else {
                labeledField("Server address (Base URL)") {
                    TextField("http://127.0.0.1:11434/v1", text: $draft.baseUrl)
                        .textFieldStyle(.roundedBorder)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .accessibilityLabel("Base URL")
                }
                Text("Where Pip finds the model program. “127.0.0.1” means this Mac; the number after the colon is the program's port. Leave the default unless you changed it in that app.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)

                Toggle(isOn: $draft.allowRemote) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Allow an online server")
                            .font(PipTypeRole.metadata.font(in: theme))
                        Text("Off by default. Turn on only to use a service on the internet — your messages and file contents will leave this Mac. (Technical name: remote endpoint.)")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                }
                .toggleStyle(.switch)
                .accessibilityLabel("Allow Remote Endpoint")

                if draft.allowRemote {
                    Text("⚠️ Remote provider enabled: prompts, file excerpts and tool results will be sent to \(draft.resolvedBaseURL).")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
    }

    private var localMlxAdapterCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text("Add-on (LoRA adapter)")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer()
                if store.hasActiveAdapter {
                    Text(String(format: "%.2f×", adapterScaleDraft ?? store.activeAdapterScale))
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                } else {
                    Text("Base weights")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            }
            if store.hasActiveAdapter {
                Text(store.resolvedAdapterDisplayName)
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .lineLimit(1)
                Slider(
                    value: Binding(
                        get: { adapterScaleDraft ?? store.activeAdapterScale },
                        set: { adapterScaleDraft = $0 }
                    ),
                    in: 0.0...2.0,
                    step: 0.05,
                    onEditingChanged: { editing in
                        guard !editing, let committed = adapterScaleDraft else { return }
                        Task {
                            await store.setAdapterScale(committed)
                            adapterScaleDraft = nil
                        }
                    }
                )
                .disabled(store.isAdapterToggling)
                .accessibilityIdentifier("settings.mlx.adapter-scale")
                .accessibilityLabel("Active LoRA adapter scale")

                HStack(spacing: 8) {
                    Button(store.isAdapterBypassedToBase ? "Switch to LoRA" : "Compare Base (0.0×)") {
                        Task { await store.toggleAdapterBaseMode() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .disabled(store.isAdapterToggling)
                    .accessibilityIdentifier("settings.mlx.adapter-toggle")

                    Button("Detach") {
                        Task { await store.detachAdapter() }
                    }
                    .buttonStyle(.borderless)
                    .controlSize(.small)
                    .foregroundStyle(theme.palette.danger.swiftUIColor)
                    .disabled(store.isAdapterToggling)
                    .accessibilityIdentifier("settings.mlx.adapter-detach")

                    Spacer()
                }
            } else {
                Text("No add-on attached. A LoRA adapter is a small file that nudges the model's behaviour — e.g. one trained on your chats. Make or attach one in Labs → Model → Training / Weights.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(8)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .fill(theme.palette.canvas.swiftUIColor)
        )
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("settings.mlx.adapter-card")
    }

    // MARK: API key (Keychain only)

    private var apiKeySection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            sectionTitle("API key")
            Text("A password from the online service that lets Pip use your account. Only needed for online services; stored in your Mac's Keychain.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            SecureField(
                store.apiKeySaved ? "Saved in Keychain — type a new key to replace" : "Paste an API key (stored in Keychain only)",
                text: $apiKeyDraft
            )
            .textFieldStyle(.roundedBorder)
            .font(PipTypeRole.monospaced.font(in: theme))
            .accessibilityLabel("API key")

            HStack(spacing: PipSpacing.withinGroup) {
                Button("Save Key") {
                    let key = apiKeyDraft.trimmingCharacters(in: .whitespacesAndNewlines)
                    guard !key.isEmpty else { return }
                    store.saveAPIKey(key)
                    apiKeyDraft = ""
                }
                .disabled(apiKeyDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)

                Button("Clear Key") {
                    store.clearAPIKey()
                }
                .disabled(!store.apiKeySaved)

                Spacer()

                HStack(spacing: 4) {
                    Image(systemName: store.apiKeySaved ? "checkmark.circle.fill" : "circle")
                        .foregroundStyle(
                            store.apiKeySaved
                                ? theme.palette.success.swiftUIColor
                                : theme.palette.muted.swiftUIColor
                        )
                        .accessibilityHidden(true)
                    Text(store.apiKeySaved ? "Saved in Keychain" : "No key saved")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            }
            Text("The key never appears in chat settings JSON, SQLite or logs; only the Keychain holds it.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    // MARK: Model

    private var modelSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            sectionTitle("Default model for new chats")
            Text("Each model has its own strengths. Bigger models are usually smarter but slower and use more memory.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: PipSpacing.withinGroup) {
                Picker("Model", selection: $draft.defaultModel) {
                    Text("Auto (first available)").tag("")
                    ForEach(modelOptions, id: \.self) { model in
                        Text(model).tag(model)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .frame(maxWidth: .infinity)
                .accessibilityLabel("Default model")

                Button {
                    Task {
                        await refreshDraftModels(silent: false)
                    }
                } label: {
                    Label("Refresh Models", systemImage: "arrow.clockwise")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .accessibilityLabel("Refresh Models")
            }
            TextField(
                draft.providerPreset.isLocalMLX
                    ? "Or type a local MLX checkpoint path or cached model id"
                    : "Or type a model id (e.g. gemma4, qwen3-coder, deepseek-reasoner)",
                text: $draft.defaultModel
            )
            .textFieldStyle(.roundedBorder)
            .font(PipTypeRole.monospaced.font(in: theme))
            .accessibilityLabel("Model identifier")
            if let modelRefreshError, !modelRefreshError.isEmpty {
                Text(modelRefreshError)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.danger.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            } else if draftModels.isEmpty {
                Text(
                    draft.providerPreset.isLocalMLX
                        ? "No local MLX checkpoints discovered yet. Cache an MLX model in ~/.cache/huggingface/hub or ~/.pip/models and click Refresh."
                        : "No models discovered yet. Start Ollama / LM Studio and click Refresh, or enter a model id above."
                )
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var modelOptions: [String] {
        ChatModelPickerOptions.options(available: draftModels, selected: draft.defaultModel)
    }

    private func refreshDraftModels(silent: Bool) async {
        modelRefreshError = nil
        let preset = draft.providerPreset
        let baseURL = preset.isLocalMLX ? nil : draft.resolvedBaseURL
        do {
            let models = try await store.fetchModels(preset: preset, baseURL: baseURL)
            guard draft.providerPreset == preset else { return }
            draftModels = models
            if draft.defaultModel.isEmpty || !models.contains(draft.defaultModel) {
                draft.defaultModel = models.first ?? draft.defaultModel
            }
            // Keep the live store's model list fresh when previewing the active preset.
            if preset == store.runtimeConfig?.providerPreset {
                await store.refreshModels(preset: preset, baseURL: baseURL)
            }
        } catch {
            guard draft.providerPreset == preset else { return }
            draftModels = []
            if !silent {
                modelRefreshError = String(describing: error)
            }
        }
    }

    // MARK: System prompt

    private var systemPromptSection: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            sectionTitle("Default instructions (all chats)")
            Text("Used by every chat that doesn't have its own instructions. Technical name: system prompt.")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            TextEditor(text: $draft.systemPrompt)
                .font(PipTypeRole.metadata.font(in: theme))
                .scrollContentBackground(.hidden)
                .frame(minHeight: 90)
                .padding(6)
                .background(theme.palette.canvas.swiftUIColor)
                .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
                .accessibilityLabel("Default instructions")
        }
    }

    // MARK: Problems & save

    private var problemList: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(problems, id: \.self) { problem in
                HStack(spacing: 6) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(theme.palette.danger.swiftUIColor)
                        .accessibilityHidden(true)
                    Text(problem)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.danger.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Settings problems")
    }

    private var saveRow: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Button("Save") {
                save()
            }
            .buttonStyle(.borderedProminent)
            .keyboardShortcut(.defaultAction)

            Button("Reset Defaults") {
                draft = ChatRuntimeConfig()
                problems = []
            }
            Spacer()
        }
    }

    private func save() {
        if let live = store.runtimeConfig {
            draft = ChatSettingsDraftMerge.adoptingLiveFields(draft, from: live)
        }
        let validation = ChatSettingsValidation.validate(draft)
        problems = validation.problems
        guard validation.isValid else { return }
        Task {
            let saved = await store.saveRuntimeConfig(draft)
            if saved {
                savedFlash = true
                store.refreshAPIKeyStatus()
            }
        }
    }

    // MARK: - Shared pieces

    private func sectionTitle(_ title: String) -> some View {
        Text(title)
            .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
    }

    private func labeledField(_ label: String, @ViewBuilder field: () -> some View) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            field()
        }
    }
}
