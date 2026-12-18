// Pip v2 · Chat·3 main state store.
//
// A `@MainActor ObservableObject` that owns every piece of chat window state:
// the thread list and selection, the live streaming buffers, the pending tool
// approval gate, pane visibility and inspector focus, and the workspace/model/
// reasoning controls. All daemon traffic goes through the injected
// `PipChatTransport`, so `PipChatStoreTests` runs against a deterministic fake
// and never spawns Python or opens a socket.

import Combine
import Foundation
import PipSchema

// MARK: - Inspector tabs

public enum ChatInspectorTab: String, CaseIterable, Identifiable {
    /// What the model sees on the next message (instructions, history, tools, documents).
    case context
    /// How the selected reply was produced: thinking, timing, size.
    case reasoning
    /// What Pip did in this chat and what it is allowed to do.
    case tools
    /// Live settings for this chat first, then app-wide setup.
    case settings
    /// Step-by-step walkthrough of one reply, with "Try it" experiments.
    case learn

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .context: return "Context"
        case .reasoning: return "Thinking"
        case .tools: return "Actions"
        case .settings: return "Settings"
        case .learn: return "Learn"
        }
    }

    public var symbolName: String {
        switch self {
        case .context: return "text.below.photo"
        case .reasoning: return "lightbulb"
        case .tools: return "hammer"
        case .settings: return "slider.horizontal.3"
        case .learn: return "graduationcap"
        }
    }

    /// 1-based index for the ⌘1–⌘4 shortcuts.
    public var shortcutNumber: Int {
        switch self {
        case .context: return 1
        case .reasoning: return 2
        case .tools: return 3
        case .settings: return 4
        case .learn: return 5
        }
    }
}

// MARK: - Connection state

public enum ChatConnectionState: Equatable {
    case idle
    case connecting
    case connected
    case failed(String)

    public var label: String {
        switch self {
        case .idle: return "Engine Stopped"
        case .connecting: return "Engine Connecting…"
        case .connected: return "Engine Ready · Loopback"
        case .failed(let detail): return "Engine Error (\(detail.prefix(48)))"
        }
    }

    /// Everyday wording for the sidebar footer; `label` keeps the technical form.
    public var friendlyLabel: String {
        switch self {
        case .idle: return "Not running"
        case .connecting: return "Starting…"
        case .connected: return "Ready"
        case .failed: return "Something went wrong"
        }
    }

    public var isConnected: Bool { self == .connected }
}

// MARK: - Approval gate

/// One verbatim banner line: a label plus the exact, untruncated value.
public struct ChatBannerEntry: Equatable, Identifiable {
    public let label: String
    public let value: String

    public init(label: String, value: String) {
        self.label = label
        self.value = value
    }

    public var id: String { label }
}

/// The tool approval gate. `bannerEntries` surfaces the exact target path, shell
/// command or payload text from the tool arguments — verbatim, never paraphrased
/// or truncated.
public struct ChatPendingApproval: Equatable, Identifiable {
    public let runId: String
    public let callId: String
    public let toolName: String
    public let arguments: [String: JSONValue]
    public let riskLevel: ChatToolRiskLevel

    public init(
        runId: String,
        callId: String,
        toolName: String,
        arguments: [String: JSONValue],
        riskLevel: ChatToolRiskLevel
    ) {
        self.runId = runId
        self.callId = callId
        self.toolName = toolName
        self.arguments = arguments
        self.riskLevel = riskLevel
    }

    public var id: String { callId }

    public var formattedArguments: String {
        JSONValue.object(arguments).prettyPrinted
    }

    private func stringValue(_ key: String) -> String? {
        guard case .string(let value)? = arguments[key] else { return nil }
        return value
    }

    public var bannerEntries: [ChatBannerEntry] {
        var entries: [ChatBannerEntry] = []
        if let path = stringValue("path") {
            entries.append(ChatBannerEntry(label: "Path", value: path))
        }
        if let command = stringValue("command") {
            entries.append(ChatBannerEntry(label: "Command", value: command))
        }
        if let url = stringValue("url") {
            entries.append(ChatBannerEntry(label: "URL", value: url))
        }
        if let method = stringValue("method") {
            entries.append(ChatBannerEntry(label: "Method", value: method))
        }
        for key in ["content", "old_text", "new_text", "patch", "payload", "message"] {
            if let payload = arguments[key] {
                let verbatim: String
                if case .string(let text) = payload {
                    verbatim = text
                } else {
                    verbatim = payload.prettyPrinted
                }
                entries.append(
                    ChatBannerEntry(
                        label: key.replacingOccurrences(of: "_", with: " ").capitalized,
                        value: verbatim
                    )
                )
            }
        }
        if entries.isEmpty {
            entries.append(ChatBannerEntry(label: "Arguments", value: formattedArguments))
        }
        return entries
    }
}

// MARK: - Store

@MainActor
public final class PipChatStore: ObservableObject {
    // Conversation list
    @Published public private(set) var threads: [ChatThread] = []
    @Published public var searchQuery: String = ""
    @Published public private(set) var selectedThreadId: String?
    @Published public private(set) var selectedThread: ChatThreadDetail?

    // Live streaming state
    @Published public private(set) var isStreaming = false
    @Published public private(set) var isCancelling = false
    @Published public private(set) var activeRunId: String?
    @Published public private(set) var activeThreadId: String?
    @Published public private(set) var activeTurns: [String: ChatTurn] = [:]
    @Published public private(set) var streamingReasoning = ""
    @Published public private(set) var streamingReasoningProvenance: ChatReasoningProvenance = .unavailable
    @Published public private(set) var streamingContent = ""
    @Published public private(set) var streamingToolCalls: [ChatToolCallRecord] = []
    @Published public private(set) var streamingRagCitations: [RagCitation] = []
    @Published public private(set) var streamingRagMeta: RagTurnMeta?
    @Published public private(set) var pendingApproval: ChatPendingApproval?
    @Published public private(set) var liveMetrics: ChatRunMetrics?

    // Model, workspace & RAG controls
    @Published public var selectedModel: String = ""
    @Published public var reasoningEffort: ChatReasoningEffort = .off
    @Published public private(set) var availableModels: [String] = []
    @Published public private(set) var workspacePath: String = ""
    @Published public private(set) var runtimeConfig: ChatRuntimeConfig?
    @Published public private(set) var tools: [ChatToolDefinition] = []
    @Published public private(set) var ragCollections: [RagCollection] = []
    /// What the next message in the selected chat would send (engine-built).
    @Published public private(set) var contextPreview: ChatContextPreview?
    @Published public private(set) var isLoadingContext = false
    /// Learn experiments, keyed by the experiment chat's thread id. Persisted in
    /// UserDefaults so the "compare with original" card survives restarts.
    @Published public private(set) var experiments: [String: ChatExperiment] = ChatExperimentLedger.load()
    @Published public private(set) var isStartingExperiment = false
    /// The reply Labs last auto-followed (so a deliberate "inspect this reply" sticks).
    public private(set) var labsFollowedTurnId: String?

    // Pane visibility & inspector focus
    @Published public var isSidebarVisible = true
    /// Details (Context first) is shown by default while chatting.
    @Published public var isInspectorVisible = true
    /// Restores Details after leaving Labs, unless the user had hidden it.
    private var inspectorVisibleBeforeLabs = true
    @Published public var inspectorTab: ChatInspectorTab = .context
    @Published public var inspectedTurnId: String?
    @Published public var inspectedToolCallId: String?

    // In-window Deep Labs studio mode (nil = normal chat layout)
    @Published public var activeLabsTab: L4WorkbenchTab?
    @Published public var isLabsChatRailVisible = true
    @Published public private(set) var labsCapabilities: LabCapabilities?
    @Published public private(set) var labsMemory: LabMemoryStatus?
    @Published public private(set) var activeAdapterId: String?
    @Published public private(set) var activeAdapterName: String?
    @Published public private(set) var activeAdapterScale: Double = 1.0
    @Published public private(set) var isAdapterToggling: Bool = false
    private var lastNonZeroAdapterScale: Double = 1.0

    // Composition & connection
    @Published public var composerDraft = ""
    @Published public private(set) var connectionState: ChatConnectionState = .idle
    @Published public private(set) var lastError: String?
    @Published public private(set) var isBootstrapped = false
    @Published public private(set) var apiKeySaved = false

    public private(set) var transport: PipChatTransport?
    public private(set) var labsTransport: PipLabsTransport?
    private let secrets: ChatSecretStoring

    /// Shared P2·2 Training Lab store. Owned here (not by a view) so a live
    /// LoRA job's SSE stream survives Labs section switches.
    public let trainingStore: PipTrainingStore
    /// Shared P2·2 LoRA adapter store, kept in sync with the chat pill state.
    public let adapterStore: PipAdapterStore
    /// Shared P3·2 white-box Internals store ("Inspect in Internals" hand-off target).
    public let internalsStore: PipInternalsStore
    /// Shared P4·1 DPO preference-pair store ("Prefer A / Prefer B" hand-off target).
    public let dpoStore: PipDPOStore
    public let grpoStore: PipGRPOStore
    /// Shared P4·3 Live Paired Compare, MLX Lessons & Human-Gated Profile Promotion store.
    public let comparePromotionStore: PipComparePromotionStore
    /// Latest active profile applied via P4·3 promote or 1-click rollback.
    @Published public private(set) var activePromotedProfile: LabActiveProfileSnapshot?
    /// The assistant turn currently marked as candidate **A** of a preference pair.
    @Published public internal(set) var preferenceCandidateTurnId: String?
    /// The engine's verdict on the latest "Prefer A / Prefer B" capture.
    @Published public private(set) var preferenceStatusMessage: String?
    @Published public private(set) var preferenceStatusIsError: Bool = false
    /// The tokenize + logit-lens run started by the latest "Inspect in Internals".
    public private(set) var internalsInspectTask: Task<Void, Never>?

    public init(
        transport: PipChatTransport? = nil,
        labsTransport: PipLabsTransport? = nil,
        secrets: ChatSecretStoring = PipChatKeychainSecretStore()
    ) {
        self.transport = transport
        self.labsTransport = labsTransport
        self.secrets = secrets
        self.trainingStore = PipTrainingStore(transport: labsTransport)
        self.adapterStore = PipAdapterStore(transport: labsTransport)
        self.internalsStore = PipInternalsStore(transport: labsTransport)
        self.dpoStore = PipDPOStore(transport: labsTransport)
        self.grpoStore = PipGRPOStore(transport: labsTransport)
        self.comparePromotionStore = PipComparePromotionStore(transport: labsTransport)
        wireAdapterStore()
        wireInternalsStore()
        wireComparePromotionStore()
    }

    /// "Run Probe on Local MLX" prefers the user's configured MLX learning model
    /// (the Training Lab base model) when it is a discovered local checkpoint.
    private func wireInternalsStore() {
        internalsStore.setPreferredModelProvider { [weak trainingStore] in
            trainingStore?.selectedBaseModel
        }
    }

    /// Route Labs-side adapter changes (attach / scale / detach / fuse / delete)
    /// back into the chat pill state without a network round trip, then refresh
    /// config, models (fused checkpoints) and capabilities in the background.
    private func wireAdapterStore() {
        adapterStore.setOnAdapterChanged { [weak self] in
            guard let self else { return }
            self.adoptAdapterState(
                id: self.adapterStore.activeAdapterId,
                name: self.adapterStore.activeAdapterName,
                path: self.adapterStore.activeAdapterPath,
                scale: self.adapterStore.adapterScale
            )
            Task { [weak self] in
                await self?.refreshConfigAndTools()
                await self?.refreshModels()
            }
        }
    }

    /// Wire P4·3 promotion and 1-click rollback so Chat's active runtime config
    /// (model, provider, adapter path/scale, RAG collection/toggle, decoder params)
    /// updates immediately without waiting for a separate restart or reload.
    private func wireComparePromotionStore() {
        comparePromotionStore.setOnProfileApplied { [weak self] profile in
            self?.applyPromotedProfile(profile)
        }
    }

    /// Immediately reflect a promoted or rolled-back profile in Chat's active runtime state.
    public func applyPromotedProfile(_ profile: LabActiveProfileSnapshot) {
        activePromotedProfile = profile
        if !profile.modelId.isEmpty {
            selectedModel = profile.modelId
            if !availableModels.contains(profile.modelId) {
                availableModels.insert(profile.modelId, at: 0)
            }
        }

        var updatedConfig = runtimeConfig ?? ChatRuntimeConfig()
        if !profile.modelId.isEmpty {
            updatedConfig.defaultModel = profile.modelId
        }
        if let preset = ChatProviderPreset(rawValue: profile.providerPreset) {
            updatedConfig.providerPreset = preset
        }
        updatedConfig.adapterPath = profile.adapterPath
        updatedConfig.adapterScale = profile.adapterScale
        if let temp = profile.temperature {
            updatedConfig.temperature = temp
        }
        if let topP = profile.topP {
            updatedConfig.topP = topP
        }
        if let maxTokens = profile.maxTokens {
            updatedConfig.maxTokens = maxTokens
        }
        runtimeConfig = updatedConfig

        adoptAdapterState(
            id: profile.adapterId,
            name: profile.adapterId,
            path: profile.adapterPath,
            scale: profile.adapterScale
        )
        adapterStore.syncActiveState(
            activeAdapterId: profile.adapterId,
            name: profile.adapterId,
            path: profile.adapterPath,
            scale: profile.adapterScale
        )

        if var detail = selectedThread {
            var rag = detail.thread.ragConfig
            rag.enabled = profile.ragEnabled
            rag.collectionId = profile.ragEnabled ? profile.ragCollectionId : nil
            let existing = detail.thread
            let updatedThread = ChatThread(
                id: existing.id,
                title: existing.title,
                workspacePath: existing.workspacePath,
                modelId: profile.modelId.isEmpty ? existing.modelId : profile.modelId,
                providerPreset: profile.providerPreset.isEmpty ? existing.providerPreset : profile.providerPreset,
                systemPrompt: existing.systemPrompt,
                reasoningEffort: existing.reasoningEffort,
                createdAtMs: existing.createdAtMs,
                updatedAtMs: existing.updatedAtMs,
                turnCount: existing.turnCount,
                toolCallCount: existing.toolCallCount,
                ragCollectionId: rag.collectionId,
                ragConfig: rag
            )
            detail.thread = updatedThread
            selectedThread = detail
            if let idx = threads.firstIndex(where: { $0.id == updatedThread.id }) {
                threads[idx] = updatedThread
            }
            if transport != nil {
                Task { [weak self] in
                    await self?.updateSelectedThreadRag(rag)
                }
            }
        }

        if transport != nil {
            Task { [weak self] in
                await self?.refreshConfigAndTools()
                await self?.refreshModels()
                await self?.refreshLabsTelemetry()
            }
        }
    }

    /// Apply adapter state learned from the Labs adapter store.
    public func adoptAdapterState(id: String?, name: String?, path: String?, scale: Double) {
        activeAdapterId = id
        activeAdapterName = id == nil ? nil : (name ?? id)
        activeAdapterScale = id == nil ? 1.0 : scale
        if id != nil, scale > 0.0001 {
            lastNonZeroAdapterScale = scale
        }
        runtimeConfig?.adapterPath = id == nil ? nil : path
        runtimeConfig?.adapterScale = id == nil ? 1.0 : scale
    }

    // MARK: - Transport & engine handoff

    /// Bind (or rebind after an engine restart) the loopback transport.
    public func attachTransport(_ transport: PipChatTransport?) {
        self.transport = transport
        if transport == nil {
            self.labsTransport = nil
            trainingStore.attachTransport(nil)
            adapterStore.attachTransport(nil)
            internalsStore.attachTransport(nil)
            dpoStore.attachTransport(nil)
            grpoStore.attachTransport(nil)
            comparePromotionStore.attachTransport(nil)
            self.labsCapabilities = nil
            self.labsMemory = nil
            self.ragCollections = []
            connectionState = .idle
            isBootstrapped = false
        }
    }

    /// Bind the shared loopback Labs transport (`/v1/labs/*`, `/v1/rag/*`).
    public func attachLabsTransport(_ transport: PipLabsTransport?) {
        self.labsTransport = transport
        trainingStore.attachTransport(transport, fallbackModels: availableModels, refreshNow: false)
        adapterStore.attachTransport(transport, refreshNow: false)
        internalsStore.attachTransport(transport)
        dpoStore.attachTransport(transport, fallbackModels: availableModels, refreshNow: false)
        grpoStore.attachTransport(transport)
        comparePromotionStore.attachTransport(
            transport,
            fallbackModels: availableModels,
            refreshNow: false
        )
        if transport == nil {
            preferenceCandidateTurnId = nil
            self.labsCapabilities = nil
            self.labsMemory = nil
            self.ragCollections = []
            self.activeAdapterId = nil
            self.activeAdapterName = nil
            self.activeAdapterScale = 1.0
        }
    }

    public func markEngineStarting() {
        connectionState = .connecting
    }

    public func markEngineStopped() {
        connectionState = .idle
    }

    public func markEngineFailed(_ detail: String) {
        connectionState = .failed(detail)
        lastError = detail
    }

    public func dismissError() {
        lastError = nil
    }

    // MARK: - Bootstrap

    public func bootstrap() async {
        guard let transport else {
            connectionState = .failed("chat engine is not connected")
            lastError = "chat engine is not connected"
            return
        }
        connectionState = .connecting
        do {
            _ = try await transport.health()
            let config = try await transport.fetchConfig()
            runtimeConfig = config
            if selectedModel.isEmpty {
                selectedModel = config.defaultModel
            }
            reasoningEffort = config.reasoningEffort
            if let models = try? await transport.listModels().models, !models.isEmpty {
                availableModels = models
                if selectedModel.isEmpty || !models.contains(selectedModel) {
                    selectedModel = models.first ?? selectedModel
                }
                if config.defaultModel.isEmpty && !selectedModel.isEmpty {
                    var updated = config
                    updated.defaultModel = selectedModel
                    if let persisted = try? await transport.saveConfig(updated) {
                        runtimeConfig = persisted
                    }
                }
            }
            tools = try await transport.listTools()
            refreshAPIKeyStatus()
            let loaded = try await transport.listThreads(search: nil)
            threads = loaded
            if let first = loaded.first {
                await selectThread(first.id)
            } else {
                selectedThread = nil
                selectedThreadId = nil
            }
            await refreshLabsTelemetry()
            connectionState = .connected
            lastError = nil
            isBootstrapped = true
        } catch {
            connectionState = .failed(Self.describe(error))
            lastError = Self.describe(error)
        }
    }

    public func refreshLabsTelemetry() async {
        guard let labsTransport else { return }
        async let capsTask: LabCapabilities? = try? labsTransport.fetchCapabilities()
        async let memTask: LabMemoryStatus? = try? labsTransport.fetchMemory()
        async let ragTask: [RagCollection]? = try? labsTransport.listRagCollections()
        let (caps, mem, cols) = await (capsTask, memTask, ragTask)
        if let caps {
            labsCapabilities = caps
            internalsStore.updateCapabilities(caps)
            dpoStore.updateCapabilities(caps)
            grpoStore.updateCapabilities(caps)
            comparePromotionStore.updateCapabilities(caps)
            syncAdapterState(from: caps)
        }
        if let mem {
            labsMemory = mem
        }
        if let cols {
            ragCollections = cols
        }
    }

    // MARK: - Active LoRA adapter (Local MLX chat hot-swap & Base toggle)

    public var isLocalMLXActive: Bool {
        runtimeConfig?.providerPreset.isLocalMLX == true
            || labsCapabilities?.activeProvider == ChatProviderPreset.mlxLocal.rawValue
    }

    public var hasActiveAdapter: Bool {
        if let aid = activeAdapterId, !aid.isEmpty { return true }
        if let path = runtimeConfig?.adapterPath, !path.isEmpty { return true }
        return false
    }

    public var resolvedAdapterDisplayName: String {
        if let name = activeAdapterName, !name.isEmpty { return name }
        if let aid = activeAdapterId, !aid.isEmpty { return aid }
        if let path = runtimeConfig?.adapterPath, !path.isEmpty {
            return URL(fileURLWithPath: path).lastPathComponent
        }
        return "LoRA"
    }

    public var isAdapterBypassedToBase: Bool {
        hasActiveAdapter && activeAdapterScale <= 0.0001
    }

    public var activeAdapterPillLabel: String {
        let scaleText = String(format: "%.2f×", activeAdapterScale)
        if isAdapterBypassedToBase {
            return "Base (0.00×) · \(resolvedAdapterDisplayName)"
        }
        return "LoRA · \(resolvedAdapterDisplayName) · \(scaleText)"
    }

    private func syncAdapterState(from caps: LabCapabilities) {
        activeAdapterId = caps.activeAdapterId
        activeAdapterName = caps.activeAdapterName
        activeAdapterScale = caps.adapterScale
        if caps.adapterScale > 0.0001 {
            lastNonZeroAdapterScale = caps.adapterScale
        }
        adapterStore.syncActiveState(
            activeAdapterId: caps.activeAdapterId,
            name: caps.activeAdapterName,
            path: caps.activeAdapterPath,
            scale: caps.adapterScale
        )
    }

    public func activateAdapter(id: String, scale: Double = 1.0) async {
        guard let labsTransport else { return }
        let clamped = min(2.0, max(0.0, scale))
        isAdapterToggling = true
        defer { isAdapterToggling = false }
        do {
            let res = try await labsTransport.activateAdapter(id: id, scale: clamped)
            activeAdapterId = res.activeAdapterId
            activeAdapterName = res.activeAdapterName ?? res.activeAdapterId
            activeAdapterScale = res.adapterScale
            if res.adapterScale > 0.0001 {
                lastNonZeroAdapterScale = res.adapterScale
            }
            runtimeConfig?.adapterPath = res.activeAdapterPath
            runtimeConfig?.adapterScale = res.adapterScale
            adapterStore.syncActiveState(
                activeAdapterId: res.activeAdapterId,
                name: activeAdapterName,
                path: res.activeAdapterPath,
                scale: res.adapterScale
            )
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func setAdapterScale(_ scale: Double) async {
        guard let aid = activeAdapterId ?? runtimeConfig?.adapterPath.map({ URL(fileURLWithPath: $0).lastPathComponent }),
              !aid.isEmpty
        else { return }
        await activateAdapter(id: aid, scale: scale)
    }

    public func detachAdapter() async {
        guard let labsTransport else { return }
        isAdapterToggling = true
        defer { isAdapterToggling = false }
        do {
            _ = try await labsTransport.detachAdapter()
            activeAdapterId = nil
            activeAdapterName = nil
            activeAdapterScale = 1.0
            runtimeConfig?.adapterPath = nil
            runtimeConfig?.adapterScale = 1.0
            adapterStore.syncActiveState(activeAdapterId: nil, name: nil, path: nil, scale: 1.0)
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    /// 1-click toggle between active LoRA and Base (`scale = 0.0`) within the
    /// same conversation without reloading base weights from disk.
    public func toggleAdapterBaseMode() async {
        guard hasActiveAdapter else { return }
        let targetId = activeAdapterId
            ?? runtimeConfig?.adapterPath.map { URL(fileURLWithPath: $0).lastPathComponent }
            ?? ""
        guard !targetId.isEmpty else { return }
        if isAdapterBypassedToBase {
            let restore = lastNonZeroAdapterScale > 0.0001 ? lastNonZeroAdapterScale : 1.0
            await activateAdapter(id: targetId, scale: restore)
        } else {
            lastNonZeroAdapterScale = activeAdapterScale > 0.0001 ? activeAdapterScale : 1.0
            await activateAdapter(id: targetId, scale: 0.0)
        }
    }

    public func refreshRagCollections() async {
        guard let labsTransport else { return }
        do {
            ragCollections = try await labsTransport.listRagCollections()
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func updateSelectedThreadRag(_ config: ThreadRagConfig) async {
        guard let transport, let threadId = selectedThreadId else { return }
        do {
            let updated = try await transport.updateThreadRag(id: threadId, config: config)
            replaceThread(updated)
            if selectedThreadId == threadId {
                selectedThread?.thread = updated
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
        await refreshContext()
    }

    /// Discover models for an arbitrary provider preset/URL without mutating
    /// the active chat store state (used by Settings draft previews).
    public func fetchModels(
        preset: ChatProviderPreset,
        baseURL: String? = nil
    ) async throws -> [String] {
        guard let transport else {
            throw PipChatAPIError.notConnected
        }
        let response = try await transport.listModels(preset: preset, baseURL: baseURL)
        return response.models
    }

    /// Select a model for chat and persist it as the default model for the
    /// active provider so restarts keep the user's choice.
    public func selectModel(_ modelId: String) async {
        selectedModel = modelId
        guard let transport, !modelId.isEmpty, var config = runtimeConfig else { return }
        guard config.defaultModel != modelId else { return }
        config.defaultModel = modelId
        if let saved = try? await transport.saveConfig(config) {
            runtimeConfig = saved
        }
        await refreshContext()
    }

    public func refreshModels(
        preset: ChatProviderPreset? = nil,
        baseURL: String? = nil
    ) async {
        guard let transport else { return }
        do {
            let response: ChatModelsResponse
            if preset != nil || baseURL != nil {
                response = try await transport.listModels(preset: preset, baseURL: baseURL)
            } else {
                response = try await transport.listModels()
            }
            let targetsActiveProvider = preset == nil
                || runtimeConfig == nil
                || preset == runtimeConfig?.providerPreset
            if targetsActiveProvider {
                availableModels = response.models
                let previousModel = selectedModel
                if !response.models.isEmpty,
                   selectedModel.isEmpty || !response.models.contains(selectedModel) {
                    selectedModel = response.models.first ?? selectedModel
                }
                if !response.model.isEmpty, selectedModel.isEmpty {
                    selectedModel = response.model
                }
                if !selectedModel.isEmpty,
                   selectedModel != previousModel,
                   var config = runtimeConfig,
                   config.defaultModel.isEmpty {
                    config.defaultModel = selectedModel
                    if let saved = try? await transport.saveConfig(config) {
                        runtimeConfig = saved
                    }
                }
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func refreshConfigAndTools() async {
        guard let transport else { return }
        if let config = try? await transport.fetchConfig() {
            runtimeConfig = config
        }
        if let tools = try? await transport.listTools() {
            self.tools = tools
        }
        await refreshLabsTelemetry()
    }

    public func refreshThreads() async {
        guard let transport else { return }
        if let loaded = try? await transport.listThreads(search: nil) {
            threads = loaded
            if let current = selectedThread,
               let updated = loaded.first(where: { $0.id == current.thread.id }),
               updated != current.thread {
                selectedThread = ChatThreadDetail(thread: updated, turns: current.turns)
            }
        }
    }

    /// Fetch the selected thread's export (JSON or Markdown) for File → Export.
    public func exportSelectedThread(format: String) async -> Data? {
        guard let transport, let threadId = selectedThreadId else { return nil }
        do {
            return try await transport.exportThread(id: threadId, format: format)
        } catch {
            lastError = Self.describe(error)
            return nil
        }
    }

    // MARK: - Threads

    public var visibleThreads: [ChatThread] {
        let query = searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else { return threads }
        return threads.filter { $0.title.localizedCaseInsensitiveContains(query) }
    }

    public func createThread() async {
        guard let transport else {
            lastError = "chat engine is not connected"
            return
        }
        do {
            let thread = try await transport.createThread(
                ChatThreadCreateRequest(
                    title: "New chat",
                    workspacePath: workspacePath.isEmpty ? nil : workspacePath,
                    modelId: selectedModel.isEmpty ? nil : selectedModel,
                    reasoningEffort: reasoningEffort
                )
            )
            threads.insert(thread, at: 0)
            await selectThread(thread.id)
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func selectThread(_ id: String) async {
        guard let transport else { return }
        do {
            let detail = try await transport.loadThread(id: id)
            selectedThreadId = id
            selectedThread = detail
            workspacePath = detail.thread.workspacePath
            if let effort = ChatReasoningEffort(rawValue: detail.thread.reasoningEffort) {
                reasoningEffort = effort
            }
            if activeLabsTab != nil {
                bindLabsToSelectedChat()
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
        await refreshContext()
    }

    public func deleteThread(_ id: String) async {
        guard let transport else { return }
        do {
            try await transport.deleteThread(id: id)
            threads.removeAll { $0.id == id }
            if experiments[id] != nil {
                forgetExperiment(threadId: id)
            }
            if selectedThreadId == id {
                selectedThread = nil
                selectedThreadId = nil
                activeTurns[id] = nil
                if let next = threads.first {
                    await selectThread(next.id)
                }
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func renameThread(_ id: String, title: String) async {
        guard let transport else { return }
        do {
            let updated = try await transport.patchThread(
                id: id,
                request: ChatThreadPatchRequest(title: title)
            )
            replaceThread(updated)
            if selectedThreadId == id {
                selectedThread?.thread = updated
            }
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func forkThread(fromTurnId: String) async {
        guard let transport, let current = selectedThreadId else { return }
        do {
            let thread = try await transport.forkThread(id: current, fromTurnId: fromTurnId)
            threads.insert(thread, at: 0)
            await selectThread(thread.id)
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    public func selectWorkspace(url: URL) async {
        workspacePath = url.path
        guard let transport, let threadId = selectedThreadId else { return }
        do {
            let updated = try await transport.patchThread(
                id: threadId,
                request: ChatThreadPatchRequest(workspacePath: url.path)
            )
            replaceThread(updated)
            selectedThread?.thread = updated
        } catch {
            lastError = Self.describe(error)
        }
        await refreshContext()
    }

    // MARK: - Sending & streaming

    /// Convenience entry point for the composer: creates a thread automatically
    /// on a fresh workspace if none is selected yet, then sends the draft.
    public func sendFromComposer() async {
        guard !isStreaming else { return }
        let trimmed = composerDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if selectedThreadId == nil {
            await createThread()
        }
        await sendMessage()
    }

    public func sendMessage(
        _ content: String? = nil,
        modelOverride: String? = nil,
        temperatureOverride: Double? = nil,
        keepsComposerDraft: Bool = false
    ) async {
        guard !isStreaming else { return }
        let message = content ?? composerDraft
        let trimmed = message.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        guard let transport, let threadId = selectedThreadId else {
            lastError = transport == nil ? "chat engine is not connected" : "select a thread first"
            return
        }

        if !keepsComposerDraft {
            composerDraft = ""
        }
        lastError = nil

        // If Ollama or another local runtime started after Pip launched,
        // discover models once before sending so the turn doesn't fail with
        // "No model selected".
        if selectedModel.isEmpty,
           let discovered = try? await transport.listModels().models,
           !discovered.isEmpty
        {
            availableModels = discovered
            selectedModel = discovered.first ?? selectedModel
        }

        // Optimistic user turn so the transcript updates immediately.
        let userTurn = ChatTurn(
            id: "local-user-\(UUID().uuidString)",
            threadId: threadId,
            sequence: nextSequence(in: selectedThread),
            role: "user",
            content: trimmed,
            status: ChatTurnStatus.completed.rawValue,
            createdAtMs: nowMilliseconds()
        )
        appendTurnToSelected(userTurn)
        activeTurns[threadId] = nil

        let model = modelOverride ?? selectedModel
        let request = ChatSendMessageRequest(
            content: trimmed,
            modelId: model.isEmpty ? nil : model,
            reasoningEffort: reasoningEffort,
            workspacePath: workspacePath.isEmpty ? nil : workspacePath,
            temperature: temperatureOverride
        )

        isStreaming = true
        isCancelling = false
        activeThreadId = threadId
        activeRunId = nil
        streamingReasoning = ""
        streamingReasoningProvenance = .unavailable
        streamingContent = ""
        streamingToolCalls = []
        streamingRagCitations = []
        streamingRagMeta = nil
        pendingApproval = nil
        liveMetrics = nil
        syncLiveTurn()

        do {
            let stream = transport.streamMessage(threadId: threadId, request: request)
            for try await event in stream {
                handle(event)
            }
            if isStreaming {
                // The socket closed without a terminal event.
                lastError = PipChatAPIError.streamEndedWithoutTerminalEvent.description
                finalizeLiveTurn(status: .error)
            }
        } catch {
            lastError = Self.describe(error)
            if isStreaming {
                finalizeLiveTurn(status: .error)
            }
        }
        await refreshThreads()
        await refreshContext()
        if activeLabsTab != nil {
            bindLabsToSelectedChat()
        }
    }

    public func stopGeneration() async {
        guard let transport, let runId = activeRunId, isStreaming else { return }
        isCancelling = true
        do {
            try await transport.cancel(runId: runId)
        } catch {
            lastError = Self.describe(error)
        }
    }

    // MARK: - Approvals

    public func submitApproval(toolCallId: String, decision: ChatApprovalDecision) async {
        guard let transport, let runId = activeRunId else { return }
        guard let pending = pendingApproval, pending.callId == toolCallId else { return }
        do {
            try await transport.approve(runId: runId, toolCallId: toolCallId, decision: decision)
            pendingApproval = nil
            let mapped: ChatApprovalStatus
            switch decision {
            case .allowOnce: mapped = .allowOnce
            case .allowSession: mapped = .allowSession
            case .deny: mapped = .denied
            }
            updateStreamingToolCall(toolCallId) { record in
                ChatToolCallRecord(
                    callId: record.callId,
                    toolName: record.toolName,
                    arguments: record.arguments,
                    riskLevel: record.riskLevel,
                    approvalStatus: mapped,
                    outputText: record.outputText,
                    isError: record.isError,
                    durationMs: record.durationMs
                )
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    // MARK: - Pane visibility, inspector focus & in-window Labs

    public func toggleSidebar() {
        if activeLabsTab != nil {
            closeLabs()
            isSidebarVisible = true
            return
        }
        isSidebarVisible.toggle()
    }

    public func toggleInspector(tab: ChatInspectorTab? = nil) {
        if let tab {
            activeLabsTab = nil
            inspectorTab = tab
            isInspectorVisible = true
        } else if activeLabsTab != nil {
            isLabsChatRailVisible.toggle()
        } else {
            isInspectorVisible.toggle()
        }
    }

    public func selectInspectorTab(_ tab: ChatInspectorTab) {
        activeLabsTab = nil
        inspectorTab = tab
        isInspectorVisible = true
    }

    public func closeInspector() {
        isInspectorVisible = false
    }

    public func inspectTurn(_ turnId: String, tab: ChatInspectorTab = .reasoning) {
        activeLabsTab = nil
        inspectedTurnId = turnId
        inspectorTab = tab
        isInspectorVisible = true
    }

    public func inspectToolCall(_ callId: String) {
        activeLabsTab = nil
        inspectedToolCallId = callId
        inspectorTab = .tools
        isInspectorVisible = true
    }

    /// "Inspect in Internals" on an assistant turn: pre-populate the inline
    /// LLM → Internals lab with the text of the preceding stored user turn,
    /// open Labs on the LLM tab, and (when a local MLX probe can run) start the
    /// tokenize + logit-lens probes. Returns the hand-off, or nil when the turn
    /// is not an assistant turn with a preceding user prompt in this thread.
    @discardableResult
    public func inspectInInternals(
        turnId: String,
        runProbes: Bool = true
    ) -> PipInternalsInspectRequest? {
        guard let detail = selectedThread,
              let request = PipInternalsInspectRequest.from(
                turns: detail.turns,
                assistantTurnId: turnId,
                systemPrompt: detail.thread.systemPrompt
              ) else {
            return nil
        }
        internalsStore.updateCapabilities(labsCapabilities)
        internalsStore.prepareInspect(request)
        openLabs(.llm)
        internalsInspectTask?.cancel()
        internalsInspectTask = nil
        if runProbes, internalsStore.canRunProbes {
            let internals = internalsStore
            internalsInspectTask = Task { await internals.runInspectProbes() }
        }
        return request
    }

    // MARK: - P4·1 "Prefer A / Prefer B" preference-pair capture

    /// Mark (or unmark) one assistant turn as candidate **A** of a preference
    /// pair. The next assistant turn the user acts on offers "Prefer A" /
    /// "Prefer B", which appends the validated pair through
    /// `POST /v1/labs/preferences`.
    public func togglePreferenceCandidate(turnId: String) {
        dpoStore.dismissMessages()
        preferenceStatusMessage = nil
        preferenceStatusIsError = false
        if preferenceCandidateTurnId == turnId {
            preferenceCandidateTurnId = nil
        } else {
            preferenceCandidateTurnId = turnId
        }
    }

    public func clearPreferenceCandidate() {
        preferenceCandidateTurnId = nil
    }

    public func dismissPreferenceStatus() {
        preferenceStatusMessage = nil
        preferenceStatusIsError = false
    }

    /// Resolve the stored title of the pending candidate turn for UI labels.
    public var preferenceCandidateSummary: String? {
        guard let turnId = preferenceCandidateTurnId,
              let turn = selectedThread?.turns.first(where: { $0.id == turnId }) else {
            return nil
        }
        let text = turn.content.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.count > 72 ? String(text.prefix(71)) + "…" : text
    }

    /// Save `(chosen, rejected)` as one preference pair and report the outcome
    /// in the DPO Lab's status line. Returns `true` when the engine accepted it.
    @discardableResult
    public func savePreferencePair(
        chosenTurnId: String,
        rejectedTurnId: String
    ) async -> Bool {
        let saved = await dpoStore.capturePairFromTurns(
            chosenTurnId: chosenTurnId,
            rejectedTurnId: rejectedTurnId,
            sourceKind: "forked_thread"
        )
        if saved {
            preferenceCandidateTurnId = nil
            preferenceStatusIsError = false
            preferenceStatusMessage = dpoStore.statusMessage
                ?? "Saved the preference pair to the DPO Lab."
        } else {
            preferenceStatusIsError = true
            preferenceStatusMessage = dpoStore.errorMessage
                ?? "The engine rejected this preference pair."
        }
        return saved
    }

    /// Open a Deep Research Lab directly inside the main window, keeping chat
    /// as a compact companion rail on the side.
    public func openLabs(_ tab: L4WorkbenchTab = .llm) {
        if activeLabsTab == nil {
            inspectorVisibleBeforeLabs = isInspectorVisible
        }
        activeLabsTab = tab
        isInspectorVisible = false
        bindLabsToSelectedChat()
    }

    /// Point the Labs at the selected chat so they always describe the
    /// conversation in front of the user:
    /// * LLM → Internals follows the chat's latest reply (prompt + instructions),
    ///   unless the user deliberately inspected another reply of this chat;
    /// * the Training Lab pre-selects this chat when nothing is selected yet.
    /// Never runs a probe or a job — it only seeds inputs.
    public func bindLabsToSelectedChat() {
        guard let detail = selectedThread else { return }
        let latestReply = detail.turns.last { turn in
            !turn.isUser && !turn.content.isEmpty && !turn.id.hasPrefix("local-")
        }
        if let latestReply {
            let current = internalsStore.lastInspect
            let follows = current == nil
                || current?.threadId != detail.thread.id
                || current?.turnId == labsFollowedTurnId
            if follows, current?.turnId != latestReply.id,
               let request = PipInternalsInspectRequest.from(
                   turns: detail.turns,
                   assistantTurnId: latestReply.id,
                   systemPrompt: detail.thread.systemPrompt.isEmpty
                       ? runtimeConfig?.systemPrompt
                       : detail.thread.systemPrompt
               ) {
                internalsStore.updateCapabilities(labsCapabilities)
                internalsStore.prepareInspect(request)
                labsFollowedTurnId = latestReply.id
            }
        }
        if trainingStore.selectedThreadIds.isEmpty, detail.thread.turnCount > 0 {
            trainingStore.selectedThreadIds = [detail.thread.id]
        }
    }

    /// Return from in-window Deep Labs studio mode to the full Chat workspace.
    public func closeLabs() {
        activeLabsTab = nil
        isInspectorVisible = inspectorVisibleBeforeLabs
    }

    /// Toggle in-window Deep Labs studio mode (⌘⇧L).
    public func toggleLabs(tab: L4WorkbenchTab = .llm) {
        if activeLabsTab != nil {
            closeLabs()
        } else {
            openLabs(tab)
        }
    }

    /// Show or hide the compact chat companion rail while working in Labs.
    public func toggleLabsChatRail() {
        isLabsChatRailVisible.toggle()
    }

    // MARK: - Settings & tools policies

    @discardableResult
    public func saveRuntimeConfig(_ config: ChatRuntimeConfig) async -> Bool {
        guard let transport else { return false }
        do {
            let saved = try await transport.saveConfig(config)
            runtimeConfig = saved
            if !saved.defaultModel.isEmpty {
                selectedModel = saved.defaultModel
            }
            if let discovered = try? await transport.listModels(
                preset: saved.providerPreset,
                baseURL: saved.providerPreset.isLocalMLX ? nil : saved.resolvedBaseURL
            ) {
                availableModels = discovered.models
                if !discovered.models.isEmpty,
                   selectedModel.isEmpty || (saved.defaultModel.isEmpty && !discovered.models.contains(selectedModel)) {
                    selectedModel = discovered.models.first ?? selectedModel
                    if saved.defaultModel.isEmpty, !selectedModel.isEmpty {
                        var persistedConfig = saved
                        persistedConfig.defaultModel = selectedModel
                        if let persisted = try? await transport.saveConfig(persistedConfig) {
                            runtimeConfig = persisted
                        }
                    }
                }
            } else {
                availableModels = saved.defaultModel.isEmpty ? [] : [saved.defaultModel]
                selectedModel = saved.defaultModel
            }
            await refreshLabsTelemetry()
            await refreshContext()
            lastError = nil
            return true
        } catch {
            lastError = Self.describe(error)
            return false
        }
    }

    public func setToolPolicy(name: String, policy: ChatToolPolicy) async {
        guard let transport else { return }
        do {
            let updated = try await transport.updateToolPolicy(toolName: name, policy: policy)
            tools = updated
            var policies = runtimeConfig?.toolPolicies ?? [:]
            policies[name] = policy
            runtimeConfig?.toolPolicies = policies
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
        await refreshContext()
    }

    // MARK: - Learn: re-run one message with one change

    /// Re-send the user message behind `replyTurnId` in a new experiment chat
    /// with exactly one thing changed. The original chat is never modified:
    /// the engine branches *before* that message, the change is applied to the
    /// branch (or to this one message only), and the message is sent again.
    @discardableResult
    public func runExperiment(replyTurnId: String, change: ChatExperimentChange) async -> String? {
        guard let transport, let detail = selectedThread, !isStreaming, !isStartingExperiment else {
            return nil
        }
        guard let replyIndex = detail.turns.firstIndex(where: { $0.id == replyTurnId }),
              let user = detail.turns[..<replyIndex].last(where: { $0.isUser }) else {
            lastError = "Couldn't find the message behind that reply."
            return nil
        }
        isStartingExperiment = true
        defer { isStartingExperiment = false }
        let originalThread = detail.thread
        let title = "Experiment · \(change.shortLabel) · \(originalThread.title)"
        do {
            var fork = try await transport.forkThread(
                id: originalThread.id,
                request: ChatForkRequest(
                    fromTurnId: user.id,
                    includeTarget: false,
                    title: String(title.prefix(200))
                )
            )
            switch change {
            case .instructions(let text):
                fork = try await transport.patchThread(id: fork.id, request: ChatThreadPatchRequest(systemPrompt: text))
            case .think(let effort):
                fork = try await transport.patchThread(id: fork.id, request: ChatThreadPatchRequest(reasoningEffort: effort))
            case .creativity, .model:
                break
            }
            let experiment = ChatExperiment(
                experimentThreadId: fork.id,
                originalThreadId: originalThread.id,
                originalReplyTurnId: replyTurnId,
                message: user.content,
                change: change
            )
            experiments[fork.id] = experiment
            ChatExperimentLedger.save(experiments)
            threads.insert(fork, at: 0)
            await selectThread(fork.id)
            inspectedTurnId = nil
            selectInspectorTab(.learn)
            var modelOverride: String?
            var temperatureOverride: Double?
            switch change {
            case .creativity(let value): temperatureOverride = value
            case .model(let model): modelOverride = model
            case .think, .instructions: break
            }
            await sendMessage(
                user.content,
                modelOverride: modelOverride,
                temperatureOverride: temperatureOverride,
                keepsComposerDraft: true
            )
            return fork.id
        } catch {
            lastError = Self.describe(error)
            return nil
        }
    }

    // MARK: - Editing what the model sees

    /// Send `text` to the model instead of the transcript text of `turnId`
    /// from now on. Saving the original text again clears the edit.
    @discardableResult
    public func editTurnContext(turnId: String, text: String) async -> Bool {
        await patchTurnContext(turnId: turnId, request: ChatTurnContextPatchRequest(overrideText: text))
    }

    /// Leave `turnId` out of what the model receives (or put it back).
    @discardableResult
    public func setTurnExcluded(turnId: String, excluded: Bool) async -> Bool {
        await patchTurnContext(turnId: turnId, request: ChatTurnContextPatchRequest(excluded: excluded))
    }

    /// Undo both the edit and the leave-out for `turnId`.
    @discardableResult
    public func resetTurnContext(turnId: String) async -> Bool {
        await patchTurnContext(turnId: turnId, request: ChatTurnContextPatchRequest(reset: true))
    }

    private func patchTurnContext(turnId: String, request: ChatTurnContextPatchRequest) async -> Bool {
        guard let transport, let threadId = selectedThreadId else { return false }
        do {
            _ = try await transport.patchTurnContext(threadId: threadId, turnId: turnId, request: request)
            if let detail = try? await transport.loadThread(id: threadId), selectedThreadId == threadId {
                selectedThread = detail
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
            return false
        }
        await refreshContext()
        return true
    }

    /// The original reply an experiment chat is compared against, if any.
    public func experimentOriginalReply(for experiment: ChatExperiment) async -> ChatTurn? {
        guard let transport else { return nil }
        guard let detail = try? await transport.loadThread(id: experiment.originalThreadId) else {
            return nil
        }
        return detail.turns.first { $0.id == experiment.originalReplyTurnId }
    }

    public func forgetExperiment(threadId: String) {
        experiments[threadId] = nil
        ChatExperimentLedger.save(experiments)
    }

    // MARK: - Live, per-chat controls (Details → Settings → This chat, Labs chat controls)

    /// Fetch what the next message in the selected chat would send to the model.
    public func refreshContext() async {
        guard let transport, let threadId = selectedThreadId else {
            contextPreview = nil
            return
        }
        isLoadingContext = true
        defer { isLoadingContext = false }
        do {
            let preview = try await transport.threadContext(id: threadId)
            if selectedThreadId == threadId {
                contextPreview = preview
            }
        } catch {
            if selectedThreadId == threadId {
                contextPreview = nil
            }
        }
    }

    /// Live context budget for the selected chat, including the unsent draft.
    public var contextBudget: ChatContextBudget {
        let preview = contextPreview?.threadId == selectedThreadId ? contextPreview : nil
        return ChatContextBudget(preview: preview, draft: composerDraft)
    }

    /// Save instructions that apply only to the selected chat (empty falls back
    /// to the app-wide default). Takes effect on the next message.
    @discardableResult
    public func updateSelectedThreadInstructions(_ instructions: String) async -> Bool {
        guard let transport, let threadId = selectedThreadId else { return false }
        guard selectedThread?.thread.systemPrompt != instructions else { return true }
        do {
            let updated = try await transport.patchThread(
                id: threadId,
                request: ChatThreadPatchRequest(systemPrompt: instructions)
            )
            replaceThread(updated)
            if selectedThreadId == threadId {
                selectedThread?.thread = updated
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
            return false
        }
        await refreshContext()
        return true
    }

    /// Change how hard the model thinks; remembered on the selected chat.
    public func setReasoningEffort(_ effort: ChatReasoningEffort) async {
        reasoningEffort = effort
        guard let transport, let threadId = selectedThreadId,
              selectedThread?.thread.reasoningEffort != effort.rawValue else { return }
        if let updated = try? await transport.patchThread(
            id: threadId,
            request: ChatThreadPatchRequest(reasoningEffort: effort)
        ) {
            replaceThread(updated)
            if selectedThreadId == threadId {
                selectedThread?.thread = updated
            }
        }
    }

    /// Live generation knobs (temperature, length, step budget) without the
    /// provider/model churn of a full Settings save. Applies to the next message.
    @discardableResult
    public func updateGeneration(_ mutate: (inout ChatRuntimeConfig) -> Void) async -> Bool {
        guard let transport, var config = runtimeConfig else { return false }
        let before = config
        mutate(&config)
        guard config != before else { return true }
        guard ChatSettingsValidation.validate(config).isValid else { return false }
        do {
            runtimeConfig = try await transport.saveConfig(config)
            lastError = nil
            return true
        } catch {
            lastError = Self.describe(error)
            return false
        }
    }

    // MARK: - API key (Keychain only, never SQLite)

    public func refreshAPIKeyStatus() {
        let saved = ((try? secrets.load()) ?? nil) != nil
        if apiKeySaved != saved {
            apiKeySaved = saved
        }
    }

    public func saveAPIKey(_ secret: String) {
        guard !secret.isEmpty else { return }
        do {
            try secrets.store(secret)
            apiKeySaved = true
        } catch {
            lastError = "could not store API key in Keychain: \(error)"
        }
    }

    public func clearAPIKey() {
        do {
            try secrets.delete()
            apiKeySaved = false
        } catch {
            lastError = "could not remove API key from Keychain: \(error)"
        }
    }

    /// The per-request API key, provided only when the user explicitly enabled a
    /// remote provider. Loopback providers never see a key.
    public func apiKeyIfRemoteEnabled() -> String? {
        guard runtimeConfig?.allowRemote == true else { return nil }
        return try? secrets.load()
    }

    // MARK: - Live turn synthesis

    /// The in-flight assistant turn, rebuilt from the streaming buffers.
    public var liveTurn: ChatTurn? {
        guard let threadId = activeThreadId, isStreaming else { return nil }
        return activeTurns[threadId]
    }

    // MARK: - Event handling

    private func handle(_ event: ChatStreamEvent) {
        switch event {
        case .runStarted(let started):
            activeRunId = started.runId
            activeThreadId = started.threadId
            streamingReasoning = ""
            streamingReasoningProvenance = .unavailable
            streamingContent = ""
            streamingToolCalls = []
            streamingRagCitations = []
            streamingRagMeta = nil
            pendingApproval = nil
            liveMetrics = nil
            syncLiveTurn()

        case .turnStarted:
            streamingReasoning = ""
            streamingReasoningProvenance = .unavailable
            streamingContent = ""
            liveMetrics = nil
            syncLiveTurn()

        case .ragRetrieved(let retrieved):
            streamingRagCitations = retrieved.citations
            streamingRagMeta = retrieved.turnMeta
            syncLiveTurn()

        case .reasoningDelta(let delta):
            streamingReasoning += delta.text
            streamingReasoningProvenance = delta.provenance
            syncLiveTurn()

        case .contentDelta(let delta):
            streamingContent += delta.text
            syncLiveTurn()

        case .toolCallStarted(let started):
            upsertStreamingToolCall(
                ChatToolCallRecord(
                    callId: started.callId,
                    toolName: started.toolName,
                    arguments: started.arguments,
                    riskLevel: started.riskLevel,
                    approvalStatus: .auto
                )
            )

        case .toolApprovalRequired(let approval):
            upsertStreamingToolCall(
                ChatToolCallRecord(
                    callId: approval.callId,
                    toolName: approval.toolName,
                    arguments: approval.arguments,
                    riskLevel: approval.riskLevel,
                    approvalStatus: .pending
                )
            )
            pendingApproval = ChatPendingApproval(
                runId: approval.runId,
                callId: approval.callId,
                toolName: approval.toolName,
                arguments: approval.arguments,
                riskLevel: approval.riskLevel
            )

        case .toolResult(let result):
            updateStreamingToolCall(result.callId) { record in
                ChatToolCallRecord(
                    callId: record.callId,
                    toolName: result.toolName,
                    arguments: record.arguments,
                    riskLevel: record.riskLevel,
                    approvalStatus: result.approvalStatus,
                    outputText: result.outputText,
                    isError: result.isError,
                    durationMs: result.durationMs
                )
            }
            if pendingApproval?.callId == result.callId {
                pendingApproval = nil
            }

        case .metrics(let metrics):
            liveMetrics = metrics.metrics
            syncLiveTurn()

        case .turnCompleted(let completed):
            finalizeTurn(completed)

        case .error(let error):
            lastError = error.message.isEmpty ? error.code : error.message

        case .cancelled:
            finalizeLiveTurn(status: .cancelled)

        case .unknown:
            break
        }
    }

    private func finalizeTurn(_ completed: ChatTurnCompleted) {
        let citations = completed.ragCitations.isEmpty ? streamingRagCitations : completed.ragCitations
        let meta = completed.ragMeta ?? streamingRagMeta
        let turn = ChatTurn(
            id: completed.turnId,
            threadId: activeThreadId ?? "",
            sequence: nextSequence(in: selectedThread),
            role: "assistant",
            content: completed.content,
            reasoningText: completed.reasoning.text,
            reasoningProvenance: completed.reasoning.provenance.rawValue,
            thinkingTokens: completed.reasoning.thinkingTokens,
            promptTokens: completed.metrics.promptTokens,
            completionTokens: completed.metrics.completionTokens,
            cachedPromptTokens: completed.metrics.cachedPromptTokens,
            ttftMs: completed.metrics.ttftMs,
            totalMs: completed.metrics.totalMs,
            modelId: selectedModel,
            status: completed.status.rawValue,
            createdAtMs: nowMilliseconds(),
            toolCalls: completed.toolCalls,
            ragCitations: citations,
            ragMeta: meta
        )
        appendTurnToSelected(turn)
        clearStreamingState()
    }

    private func finalizeLiveTurn(status: ChatTurnStatus) {
        guard let threadId = activeThreadId else {
            clearStreamingState()
            return
        }
        let tools = streamingToolCalls
        let turn = ChatTurn(
            id: activeRunId ?? "local-assistant-\(UUID().uuidString)",
            threadId: threadId,
            sequence: nextSequence(in: selectedThread),
            role: "assistant",
            content: streamingContent,
            reasoningText: streamingReasoning,
            reasoningProvenance: streamingReasoningProvenance.rawValue,
            thinkingTokens: liveMetrics?.thinkingTokens,
            promptTokens: liveMetrics?.promptTokens,
            completionTokens: liveMetrics?.completionTokens,
            cachedPromptTokens: liveMetrics?.cachedPromptTokens,
            ttftMs: liveMetrics?.ttftMs,
            totalMs: liveMetrics?.totalMs,
            modelId: selectedModel,
            status: status.rawValue,
            createdAtMs: nowMilliseconds(),
            toolCalls: tools,
            ragCitations: streamingRagCitations,
            ragMeta: streamingRagMeta
        )
        appendTurnToSelected(turn)
        clearStreamingState()
    }

    private func clearStreamingState() {
        isStreaming = false
        isCancelling = false
        activeRunId = nil
        activeThreadId = nil
        streamingReasoning = ""
        streamingReasoningProvenance = .unavailable
        streamingContent = ""
        streamingToolCalls = []
        streamingRagCitations = []
        streamingRagMeta = nil
        pendingApproval = nil
        liveMetrics = nil
        activeTurns.removeAll()
    }

    private func syncLiveTurn() {
        guard let threadId = activeThreadId else { return }
        let placeholder = ChatTurn(
            id: activeRunId ?? "live",
            threadId: threadId,
            sequence: nextSequence(in: selectedThread),
            role: "assistant",
            content: streamingContent,
            reasoningText: streamingReasoning,
            reasoningProvenance: streamingReasoningProvenance.rawValue,
            thinkingTokens: liveMetrics?.thinkingTokens,
            promptTokens: liveMetrics?.promptTokens,
            completionTokens: liveMetrics?.completionTokens,
            cachedPromptTokens: liveMetrics?.cachedPromptTokens,
            ttftMs: liveMetrics?.ttftMs,
            totalMs: liveMetrics?.totalMs,
            modelId: selectedModel,
            status: ChatTurnStatus.streaming.rawValue,
            createdAtMs: nowMilliseconds(),
            toolCalls: streamingToolCalls,
            ragCitations: streamingRagCitations,
            ragMeta: streamingRagMeta
        )
        activeTurns[threadId] = placeholder
    }

    // MARK: - Local mutation helpers

    private func nextSequence(in detail: ChatThreadDetail?) -> Int {
        (detail?.turns.map(\.sequence).max() ?? -1) + 1
    }

    private func appendTurnToSelected(_ turn: ChatTurn) {
        guard selectedThreadId == turn.threadId, selectedThread != nil else { return }
        selectedThread?.turns.append(turn)
    }

    private func upsertStreamingToolCall(_ record: ChatToolCallRecord) {
        if let index = streamingToolCalls.firstIndex(where: { $0.callId == record.callId }) {
            streamingToolCalls[index] = record
        } else {
            streamingToolCalls.append(record)
        }
        syncLiveTurn()
    }

    private func updateStreamingToolCall(
        _ callId: String,
        transform: (ChatToolCallRecord) -> ChatToolCallRecord
    ) {
        guard let index = streamingToolCalls.firstIndex(where: { $0.callId == callId }) else {
            return
        }
        streamingToolCalls[index] = transform(streamingToolCalls[index])
        syncLiveTurn()
    }

    private func replaceThread(_ thread: ChatThread) {
        guard let index = threads.firstIndex(where: { $0.id == thread.id }) else { return }
        threads[index] = thread
    }

    private func nowMilliseconds() -> Int {
        Int(Date().timeIntervalSince1970 * 1_000)
    }

    private static func describe(_ error: Error) -> String {
        if let api = error as? PipChatAPIError {
            return api.description
        }
        return String(describing: error)
    }
}
