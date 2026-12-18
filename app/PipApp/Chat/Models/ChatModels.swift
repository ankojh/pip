// Pip v2 · Chat·3 wire models.
//
// These Codable mirrors of `engine/pip_chat/contracts.py` are the single Swift
// source of truth for every field name the local chat daemon emits. Decoding and
// encoding use `.convertFromSnakeCase` / `.convertToSnakeCase`, so a Swift
// property like `toolCallId` maps exactly onto the wire key `tool_call_id`.
//
// No model in this file ever carries a secret: remote API keys arrive per request
// through `X-Pip-Api-Key` and never appear in any persisted or logged JSON.

import Foundation
import PipSchema

// MARK: - Codable plumbing

/// Shared JSON encoder/decoder configured with the daemon's snake_case wire keys.
public enum ChatJSON {
    public static func encoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }

    public static func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }
}

public extension JSONValue {
    /// Pretty-printed JSON for verbatim argument/output previews. Never truncated.
    var prettyPrinted: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(self) else { return "{}" }
        return String(decoding: data, as: UTF8.self)
    }
}

// MARK: - Enumerations

public enum ChatProviderPreset: String, Codable, CaseIterable, Identifiable, Sendable {
    case localOllama = "local_ollama"
    case mlxLocal = "mlx_local"
    case localLMStudio = "local_lmstudio"
    case localCustom = "local_custom"
    case remoteOpenAICompatible = "remote_openai_compatible"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .localOllama: return "Local Ollama"
        case .mlxLocal: return "Local MLX"
        case .localLMStudio: return "Local LM Studio"
        case .localCustom: return "Custom Local"
        case .remoteOpenAICompatible: return "OpenAI / DeepSeek / OpenRouter (Remote)"
        }
    }

    /// The preset's local default endpoint, matching `DEFAULT_BASE_URLS` in the engine.
    public var defaultBaseURL: String {
        switch self {
        case .localOllama: return "http://127.0.0.1:11434/v1"
        case .mlxLocal: return "mlx://local"
        case .localLMStudio: return "http://127.0.0.1:1234/v1"
        case .localCustom: return "http://127.0.0.1:11434/v1"
        case .remoteOpenAICompatible: return "https://api.openai.com/v1"
        }
    }

    public var isRemote: Bool { self == .remoteOpenAICompatible }
    public var isLocalMLX: Bool { self == .mlxLocal }
    public var requiresBaseURL: Bool { self != .mlxLocal }
}

public enum ChatReasoningEffort: String, Codable, CaseIterable, Identifiable {
    case off
    case low
    case medium
    case high

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .off: return "Off"
        case .low: return "Low"
        case .medium: return "Medium"
        case .high: return "High"
        }
    }
}

public enum ChatReasoningProvenance: String, Codable, CaseIterable {
    case native
    case tagParsed = "tag_parsed"
    case unavailable

    public var title: String {
        switch self {
        case .native: return "Native Reasoning"
        case .tagParsed: return "Tag-Parsed <think>"
        case .unavailable: return "Unavailable"
        }
    }
}

public enum ChatToolRiskLevel: String, Codable, CaseIterable {
    case read
    case write
    case shell
    case network

    public var title: String {
        switch self {
        case .read: return "Read"
        case .write: return "Write"
        case .shell: return "Shell"
        case .network: return "Network"
        }
    }
}

public enum ChatToolPolicy: String, Codable, CaseIterable, Identifiable {
    case auto
    case ask
    case disabled

    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .auto: return "Auto"
        case .ask: return "Ask"
        case .disabled: return "Disabled"
        }
    }
}

public enum ChatApprovalDecision: String, Codable {
    case allowOnce = "allow_once"
    case allowSession = "allow_session"
    case deny
}

public enum ChatApprovalStatus: String, Codable {
    case auto
    case allowOnce = "allow_once"
    case allowSession = "allow_session"
    case denied
    case pending

    public var title: String {
        switch self {
        case .auto: return "Auto"
        case .allowOnce: return "Allowed once"
        case .allowSession: return "Allowed this session"
        case .denied: return "Denied"
        case .pending: return "Pending"
        }
    }
}

public enum ChatTurnStatus: String, Codable {
    case streaming
    case completed
    case cancelled
    case error
}

public enum ChatEventType: String, Codable {
    case runStarted = "run_started"
    case turnStarted = "turn_started"
    case ragRetrieved = "rag_retrieved"
    case reasoningDelta = "reasoning_delta"
    case contentDelta = "content_delta"
    case toolCallStarted = "tool_call_started"
    case toolApprovalRequired = "tool_approval_required"
    case toolResult = "tool_result"
    case metrics
    case turnCompleted = "turn_completed"
    case error
    case cancelled
}

// MARK: - RAG wire models

/// Per-thread RAG retrieval configuration persisted in SQLite.
public struct ThreadRagConfig: Codable, Equatable, Sendable {
    public var enabled: Bool
    public var collectionId: String?
    public var topK: Int
    public var rrfAlpha: Double
    public var minScore: Double
    public var maxContextTokens: Int

    public init(
        enabled: Bool = false,
        collectionId: String? = nil,
        topK: Int = 5,
        rrfAlpha: Double = 0.5,
        minScore: Double = 0.0,
        maxContextTokens: Int = 2_000
    ) {
        self.enabled = enabled
        self.collectionId = collectionId
        self.topK = topK
        self.rrfAlpha = rrfAlpha
        self.minScore = minScore
        self.maxContextTokens = maxContextTokens
    }

    private enum CodingKeys: String, CodingKey {
        case enabled
        case collectionId
        case topK
        case rrfAlpha
        case minScore
        case maxContextTokens
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.enabled = try container.decodeIfPresent(Bool.self, forKey: .enabled) ?? false
        self.collectionId = try container.decodeIfPresent(String.self, forKey: .collectionId)
        self.topK = try container.decodeIfPresent(Int.self, forKey: .topK) ?? 5
        self.rrfAlpha = try container.decodeIfPresent(Double.self, forKey: .rrfAlpha) ?? 0.5
        self.minScore = try container.decodeIfPresent(Double.self, forKey: .minScore) ?? 0.0
        self.maxContextTokens = try container.decodeIfPresent(Int.self, forKey: .maxContextTokens) ?? 2_000
    }

    public var isActive: Bool {
        enabled && !(collectionId?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
    }

    public var alphaBalanceLabel: String {
        if rrfAlpha <= 0.15 { return "Lexical (\(String(format: "%.2f", rrfAlpha)))" }
        if rrfAlpha >= 0.85 { return "Semantic (\(String(format: "%.2f", rrfAlpha)))" }
        return "Hybrid (\(String(format: "%.2f", rrfAlpha)))"
    }
}

/// One retrieved chunk persisted on an assistant turn and streamed via SSE.
public struct RagCitation: Codable, Equatable, Identifiable, Sendable {
    public let chunkId: String
    public let sourcePath: String
    public let lineStart: Int
    public let lineEnd: Int
    public let headingPath: String
    public let text: String
    public let tokenEstimate: Int
    public let bm25Rank: Int?
    public let bm25Score: Double?
    public let vectorRank: Int?
    public let vectorScore: Double?
    public let fusedScore: Double
    public let includedInBudget: Bool
    public let excludedReason: String?

    public var id: String { chunkId }

    public init(
        chunkId: String,
        sourcePath: String,
        lineStart: Int,
        lineEnd: Int,
        headingPath: String = "",
        text: String = "",
        tokenEstimate: Int = 0,
        bm25Rank: Int? = nil,
        bm25Score: Double? = nil,
        vectorRank: Int? = nil,
        vectorScore: Double? = nil,
        fusedScore: Double = 0.0,
        includedInBudget: Bool = true,
        excludedReason: String? = nil
    ) {
        self.chunkId = chunkId
        self.sourcePath = sourcePath
        self.lineStart = lineStart
        self.lineEnd = lineEnd
        self.headingPath = headingPath
        self.text = text
        self.tokenEstimate = tokenEstimate
        self.bm25Rank = bm25Rank
        self.bm25Score = bm25Score
        self.vectorRank = vectorRank
        self.vectorScore = vectorScore
        self.fusedScore = fusedScore
        self.includedInBudget = includedInBudget
        self.excludedReason = excludedReason
    }

    private enum CodingKeys: String, CodingKey {
        case chunkId
        case sourcePath
        case lineStart
        case lineEnd
        case headingPath
        case text
        case tokenEstimate
        case bm25Rank
        case bm25Score
        case vectorRank
        case vectorScore
        case fusedScore
        case includedInBudget
        case excludedReason
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.chunkId = try container.decode(String.self, forKey: .chunkId)
        self.sourcePath = try container.decode(String.self, forKey: .sourcePath)
        self.lineStart = try container.decodeIfPresent(Int.self, forKey: .lineStart) ?? 1
        self.lineEnd = try container.decodeIfPresent(Int.self, forKey: .lineEnd) ?? self.lineStart
        self.headingPath = try container.decodeIfPresent(String.self, forKey: .headingPath) ?? ""
        self.text = try container.decodeIfPresent(String.self, forKey: .text) ?? ""
        self.tokenEstimate = try container.decodeIfPresent(Int.self, forKey: .tokenEstimate) ?? 0
        self.bm25Rank = try container.decodeIfPresent(Int.self, forKey: .bm25Rank)
        self.bm25Score = try container.decodeIfPresent(Double.self, forKey: .bm25Score)
        self.vectorRank = try container.decodeIfPresent(Int.self, forKey: .vectorRank)
        self.vectorScore = try container.decodeIfPresent(Double.self, forKey: .vectorScore)
        self.fusedScore = try container.decodeIfPresent(Double.self, forKey: .fusedScore) ?? 0.0
        self.includedInBudget = try container.decodeIfPresent(Bool.self, forKey: .includedInBudget) ?? true
        self.excludedReason = try container.decodeIfPresent(String.self, forKey: .excludedReason)
    }

    public var sourceBasename: String {
        let last = URL(fileURLWithPath: sourcePath).lastPathComponent
        return last.isEmpty ? sourcePath : last
    }

    public var lineRangeLabel: String {
        lineStart == lineEnd ? "L\(lineStart)" : "L\(lineStart)–\(lineEnd)"
    }

    public var fusedScoreLabel: String {
        String(format: "%.4f", fusedScore)
    }

    public var bm25ScoreLabel: String {
        bm25Score.map { String(format: "%.3f", $0) } ?? "—"
    }

    public var vectorScoreLabel: String {
        vectorScore.map { String(format: "%.3f", $0) } ?? "—"
    }
}

/// Retrieval accounting and latency metadata persisted alongside turn citations.
public struct RagTurnMeta: Codable, Equatable, Sendable {
    public let collectionId: String
    public let query: String
    public let usedTokens: Int
    public let maxContextTokens: Int?
    public let timingMs: [String: Double]
    public let lexicalOnly: Bool

    public init(
        collectionId: String = "",
        query: String = "",
        usedTokens: Int = 0,
        maxContextTokens: Int? = nil,
        timingMs: [String: Double] = [:],
        lexicalOnly: Bool = false
    ) {
        self.collectionId = collectionId
        self.query = query
        self.usedTokens = usedTokens
        self.maxContextTokens = maxContextTokens
        self.timingMs = timingMs
        self.lexicalOnly = lexicalOnly
    }

    private enum CodingKeys: String, CodingKey {
        case collectionId
        case query
        case usedTokens
        case maxContextTokens
        case timingMs
        case lexicalOnly
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.collectionId = try container.decodeIfPresent(String.self, forKey: .collectionId) ?? ""
        self.query = try container.decodeIfPresent(String.self, forKey: .query) ?? ""
        self.usedTokens = try container.decodeIfPresent(Int.self, forKey: .usedTokens) ?? 0
        self.maxContextTokens = try container.decodeIfPresent(Int.self, forKey: .maxContextTokens)
        self.timingMs = try container.decodeIfPresent([String: Double].self, forKey: .timingMs) ?? [:]
        self.lexicalOnly = try container.decodeIfPresent(Bool.self, forKey: .lexicalOnly) ?? false
    }

    public var totalTimingMs: Double? {
        timingMs["total_ms"] ?? timingMs["total"] ?? timingMs.values.first
    }

    public var budgetSummary: String {
        if let max = maxContextTokens {
            return "\(usedTokens) / \(max) tok"
        }
        return "\(usedTokens) tok"
    }
}

// MARK: - Shared records

public struct ChatToolCall: Codable, Equatable {
    public let callId: String
    public let toolName: String
    public let arguments: [String: JSONValue]

    public init(callId: String, toolName: String, arguments: [String: JSONValue]) {
        self.callId = callId
        self.toolName = toolName
        self.arguments = arguments
    }

    public var argumentsJSON: String {
        JSONValue.object(arguments).prettyPrinted
    }
}

public struct ChatToolDefinition: Codable, Equatable, Identifiable {
    public let name: String
    public let description: String
    public let riskLevel: ChatToolRiskLevel
    public let policy: ChatToolPolicy
    public let parameters: [String: JSONValue]

    public init(
        name: String,
        description: String,
        riskLevel: ChatToolRiskLevel,
        policy: ChatToolPolicy,
        parameters: [String: JSONValue]
    ) {
        self.name = name
        self.description = description
        self.riskLevel = riskLevel
        self.policy = policy
        self.parameters = parameters
    }

    public var id: String { name }

    public var parametersJSON: String {
        JSONValue.object(parameters).prettyPrinted
    }
}

public struct ChatRunMetrics: Codable, Equatable {
    public let ttftMs: Double?
    public let totalMs: Double?
    public let promptTokens: Int?
    public let completionTokens: Int?
    public let thinkingTokens: Int?
    /// Input tokens the server reused from its prompt cache (only when reported).
    public let cachedPromptTokens: Int?

    public init(
        ttftMs: Double? = nil,
        totalMs: Double? = nil,
        promptTokens: Int? = nil,
        completionTokens: Int? = nil,
        thinkingTokens: Int? = nil,
        cachedPromptTokens: Int? = nil
    ) {
        self.ttftMs = ttftMs
        self.totalMs = totalMs
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.thinkingTokens = thinkingTokens
        self.cachedPromptTokens = cachedPromptTokens
    }
}

public struct ChatReasoningBlock: Codable, Equatable {
    public let text: String
    public let provenance: ChatReasoningProvenance
    public let thinkingTokens: Int?

    public init(
        text: String = "",
        provenance: ChatReasoningProvenance = .unavailable,
        thinkingTokens: Int? = nil
    ) {
        self.text = text
        self.provenance = provenance
        self.thinkingTokens = thinkingTokens
    }
}

public struct ChatToolCallRecord: Codable, Equatable, Identifiable {
    public let callId: String
    public let toolName: String
    public let arguments: [String: JSONValue]
    public let riskLevel: ChatToolRiskLevel
    public let approvalStatus: ChatApprovalStatus
    public let outputText: String
    public let isError: Bool
    public let durationMs: Int?

    public var id: String { callId }

    public init(
        callId: String,
        toolName: String,
        arguments: [String: JSONValue],
        riskLevel: ChatToolRiskLevel = .read,
        approvalStatus: ChatApprovalStatus = .auto,
        outputText: String = "",
        isError: Bool = false,
        durationMs: Int? = nil
    ) {
        self.callId = callId
        self.toolName = toolName
        self.arguments = arguments
        self.riskLevel = riskLevel
        self.approvalStatus = approvalStatus
        self.outputText = outputText
        self.isError = isError
        self.durationMs = durationMs
    }

    public var argumentsJSON: String {
        JSONValue.object(arguments).prettyPrinted
    }
}

// MARK: - Store records

public struct ChatThread: Codable, Equatable, Identifiable {
    public let id: String
    public let title: String
    public let workspacePath: String
    public let modelId: String
    public let providerPreset: String
    public let systemPrompt: String
    public let reasoningEffort: String
    public let createdAtMs: Int
    public let updatedAtMs: Int
    public let turnCount: Int
    public let toolCallCount: Int
    public let ragCollectionId: String?
    public let ragConfig: ThreadRagConfig

    public init(
        id: String,
        title: String,
        workspacePath: String,
        modelId: String = "",
        providerPreset: String = ChatProviderPreset.localOllama.rawValue,
        systemPrompt: String = "",
        reasoningEffort: String = ChatReasoningEffort.off.rawValue,
        createdAtMs: Int = 0,
        updatedAtMs: Int = 0,
        turnCount: Int = 0,
        toolCallCount: Int = 0,
        ragCollectionId: String? = nil,
        ragConfig: ThreadRagConfig = ThreadRagConfig()
    ) {
        self.id = id
        self.title = title
        self.workspacePath = workspacePath
        self.modelId = modelId
        self.providerPreset = providerPreset
        self.systemPrompt = systemPrompt
        self.reasoningEffort = reasoningEffort
        self.createdAtMs = createdAtMs
        self.updatedAtMs = updatedAtMs
        self.turnCount = turnCount
        self.toolCallCount = toolCallCount
        self.ragCollectionId = ragCollectionId ?? ragConfig.collectionId
        self.ragConfig = ragConfig
    }

    private enum CodingKeys: String, CodingKey {
        case id
        case title
        case workspacePath
        case modelId
        case providerPreset
        case systemPrompt
        case reasoningEffort
        case createdAtMs
        case updatedAtMs
        case turnCount
        case toolCallCount
        case ragCollectionId
        case ragConfig
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.id = try container.decode(String.self, forKey: .id)
        self.title = try container.decodeIfPresent(String.self, forKey: .title) ?? ""
        self.workspacePath = try container.decodeIfPresent(String.self, forKey: .workspacePath) ?? ""
        self.modelId = try container.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.providerPreset = try container.decodeIfPresent(String.self, forKey: .providerPreset) ?? ChatProviderPreset.localOllama.rawValue
        self.systemPrompt = try container.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
        self.reasoningEffort = try container.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? ChatReasoningEffort.off.rawValue
        self.createdAtMs = try container.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.updatedAtMs = try container.decodeIfPresent(Int.self, forKey: .updatedAtMs) ?? 0
        self.turnCount = try container.decodeIfPresent(Int.self, forKey: .turnCount) ?? 0
        self.toolCallCount = try container.decodeIfPresent(Int.self, forKey: .toolCallCount) ?? 0
        let decodedConfig = try container.decodeIfPresent(ThreadRagConfig.self, forKey: .ragConfig) ?? ThreadRagConfig()
        self.ragConfig = decodedConfig
        self.ragCollectionId = try container.decodeIfPresent(String.self, forKey: .ragCollectionId) ?? decodedConfig.collectionId
    }

    public var reasoningEffortValue: ChatReasoningEffort {
        ChatReasoningEffort(rawValue: reasoningEffort) ?? .off
    }
}

public struct ChatTurn: Codable, Equatable, Identifiable {
    public let id: String
    public let threadId: String
    public let sequence: Int
    public let role: String
    public let content: String
    public let reasoningText: String
    public let reasoningProvenance: String
    public let thinkingTokens: Int?
    public let promptTokens: Int?
    public let completionTokens: Int?
    public let cachedPromptTokens: Int?
    public let ttftMs: Double?
    public let totalMs: Double?
    public let modelId: String
    public let status: String
    public let configSnapshot: [String: JSONValue]
    public let createdAtMs: Int
    public let toolCalls: [ChatToolCallRecord]
    public let ragCitations: [RagCitation]
    public let ragMeta: RagTurnMeta?
    /// Context editing: the model gets `contextOverride` instead of `content`,
    /// or nothing when `contextExcluded`. The transcript always shows `content`.
    public let contextExcluded: Bool
    public let contextOverride: String?

    public init(
        id: String,
        threadId: String,
        sequence: Int,
        role: String,
        content: String = "",
        reasoningText: String = "",
        reasoningProvenance: String = ChatReasoningProvenance.unavailable.rawValue,
        thinkingTokens: Int? = nil,
        promptTokens: Int? = nil,
        completionTokens: Int? = nil,
        cachedPromptTokens: Int? = nil,
        ttftMs: Double? = nil,
        totalMs: Double? = nil,
        modelId: String = "",
        status: String = ChatTurnStatus.completed.rawValue,
        configSnapshot: [String: JSONValue] = [:],
        createdAtMs: Int = 0,
        toolCalls: [ChatToolCallRecord] = [],
        ragCitations: [RagCitation] = [],
        ragMeta: RagTurnMeta? = nil,
        contextExcluded: Bool = false,
        contextOverride: String? = nil
    ) {
        self.contextExcluded = contextExcluded
        self.contextOverride = contextOverride
        self.id = id
        self.threadId = threadId
        self.sequence = sequence
        self.role = role
        self.content = content
        self.reasoningText = reasoningText
        self.reasoningProvenance = reasoningProvenance
        self.thinkingTokens = thinkingTokens
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.cachedPromptTokens = cachedPromptTokens
        self.ttftMs = ttftMs
        self.totalMs = totalMs
        self.modelId = modelId
        self.status = status
        self.configSnapshot = configSnapshot
        self.createdAtMs = createdAtMs
        self.toolCalls = toolCalls
        self.ragCitations = ragCitations
        self.ragMeta = ragMeta
    }

    private enum CodingKeys: String, CodingKey {
        case id
        case threadId
        case sequence
        case role
        case content
        case reasoningText
        case reasoningProvenance
        case thinkingTokens
        case promptTokens
        case completionTokens
        case cachedPromptTokens
        case ttftMs
        case totalMs
        case modelId
        case status
        case configSnapshot
        case createdAtMs
        case toolCalls
        case ragCitations
        case ragMeta
        case contextExcluded
        case contextOverride
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.contextExcluded = try container.decodeIfPresent(Bool.self, forKey: .contextExcluded) ?? false
        self.contextOverride = try container.decodeIfPresent(String.self, forKey: .contextOverride)
        self.id = try container.decode(String.self, forKey: .id)
        self.threadId = try container.decode(String.self, forKey: .threadId)
        self.sequence = try container.decodeIfPresent(Int.self, forKey: .sequence) ?? 0
        self.role = try container.decode(String.self, forKey: .role)
        self.content = try container.decodeIfPresent(String.self, forKey: .content) ?? ""
        self.reasoningText = try container.decodeIfPresent(String.self, forKey: .reasoningText) ?? ""
        self.reasoningProvenance = try container.decodeIfPresent(String.self, forKey: .reasoningProvenance) ?? ChatReasoningProvenance.unavailable.rawValue
        self.thinkingTokens = try container.decodeIfPresent(Int.self, forKey: .thinkingTokens)
        self.promptTokens = try container.decodeIfPresent(Int.self, forKey: .promptTokens)
        self.completionTokens = try container.decodeIfPresent(Int.self, forKey: .completionTokens)
        self.cachedPromptTokens = try container.decodeIfPresent(Int.self, forKey: .cachedPromptTokens)
        self.ttftMs = try container.decodeIfPresent(Double.self, forKey: .ttftMs)
        self.totalMs = try container.decodeIfPresent(Double.self, forKey: .totalMs)
        self.modelId = try container.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.status = try container.decodeIfPresent(String.self, forKey: .status) ?? ChatTurnStatus.completed.rawValue
        self.configSnapshot = try container.decodeIfPresent([String: JSONValue].self, forKey: .configSnapshot) ?? [:]
        self.createdAtMs = try container.decodeIfPresent(Int.self, forKey: .createdAtMs) ?? 0
        self.toolCalls = try container.decodeIfPresent([ChatToolCallRecord].self, forKey: .toolCalls) ?? []
        self.ragCitations = try container.decodeIfPresent([RagCitation].self, forKey: .ragCitations) ?? []
        self.ragMeta = try container.decodeIfPresent(RagTurnMeta.self, forKey: .ragMeta)
    }

    public var isUser: Bool { role == "user" }
    public var turnStatus: ChatTurnStatus {
        ChatTurnStatus(rawValue: status) ?? .completed
    }
    public var provenanceValue: ChatReasoningProvenance {
        ChatReasoningProvenance(rawValue: reasoningProvenance) ?? .unavailable
    }
}

public struct ChatThreadDetail: Codable, Equatable {
    public var thread: ChatThread
    public var turns: [ChatTurn]

    public init(thread: ChatThread, turns: [ChatTurn] = []) {
        self.thread = thread
        self.turns = turns
    }
}

// MARK: - Runtime config

public struct ChatRuntimeConfig: Codable, Equatable {
    public var providerPreset: ChatProviderPreset
    public var baseUrl: String
    public var allowRemote: Bool
    public var defaultModel: String
    public var reasoningEffort: ChatReasoningEffort
    public var temperature: Double
    public var topP: Double
    public var maxTokens: Int
    public var maxSteps: Int
    public var systemPrompt: String
    public var toolPolicies: [String: ChatToolPolicy]
    public var adapterPath: String?
    public var adapterScale: Double

    public init(
        providerPreset: ChatProviderPreset = .localOllama,
        baseUrl: String = "",
        allowRemote: Bool = false,
        defaultModel: String = "",
        reasoningEffort: ChatReasoningEffort = .off,
        temperature: Double = 0.7,
        topP: Double = 1.0,
        maxTokens: Int = 1024,
        maxSteps: Int = 8,
        systemPrompt: String = "",
        toolPolicies: [String: ChatToolPolicy] = [:],
        adapterPath: String? = nil,
        adapterScale: Double = 1.0
    ) {
        self.providerPreset = providerPreset
        self.baseUrl = baseUrl
        self.allowRemote = allowRemote
        self.defaultModel = defaultModel
        self.reasoningEffort = reasoningEffort
        self.temperature = temperature
        self.topP = topP
        self.maxTokens = maxTokens
        self.maxSteps = maxSteps
        self.systemPrompt = systemPrompt
        self.toolPolicies = toolPolicies
        self.adapterPath = adapterPath
        self.adapterScale = adapterScale
    }

    private enum CodingKeys: String, CodingKey {
        case providerPreset
        case baseUrl
        case allowRemote
        case defaultModel
        case reasoningEffort
        case temperature
        case topP
        case maxTokens
        case maxSteps
        case systemPrompt
        case toolPolicies
        case adapterPath
        case adapterScale
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.providerPreset = try container.decode(ChatProviderPreset.self, forKey: .providerPreset)
        self.baseUrl = try container.decodeIfPresent(String.self, forKey: .baseUrl) ?? ""
        self.allowRemote = try container.decodeIfPresent(Bool.self, forKey: .allowRemote) ?? false
        self.defaultModel = try container.decodeIfPresent(String.self, forKey: .defaultModel) ?? ""
        self.reasoningEffort = try container.decodeIfPresent(ChatReasoningEffort.self, forKey: .reasoningEffort) ?? .off
        self.temperature = try container.decodeIfPresent(Double.self, forKey: .temperature) ?? 0.7
        self.topP = try container.decodeIfPresent(Double.self, forKey: .topP) ?? 1.0
        self.maxTokens = try container.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 1024
        self.maxSteps = try container.decodeIfPresent(Int.self, forKey: .maxSteps) ?? 8
        self.systemPrompt = try container.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
        self.toolPolicies = try container.decodeIfPresent([String: ChatToolPolicy].self, forKey: .toolPolicies) ?? [:]
        self.adapterPath = try container.decodeIfPresent(String.self, forKey: .adapterPath)
        self.adapterScale = try container.decodeIfPresent(Double.self, forKey: .adapterScale) ?? 1.0
    }

    /// The URL the daemon will actually use (explicit or the preset default).
    public var resolvedBaseURL: String {
        baseUrl.isEmpty ? providerPreset.defaultBaseURL : baseUrl
    }
}

// MARK: - Health, models and tool listings

public struct ChatHealth: Codable, Equatable {
    public let status: String
    public let engineVersion: String
    public let uptimeS: Double
    public let providerPreset: String
    public let baseUrl: String
    public let model: String
    public let modelCount: Int
    public let activeRuns: Int

    public init(
        status: String = "ok",
        engineVersion: String = "",
        uptimeS: Double = 0,
        providerPreset: String = "",
        baseUrl: String = "",
        model: String = "",
        modelCount: Int = 0,
        activeRuns: Int = 0
    ) {
        self.status = status
        self.engineVersion = engineVersion
        self.uptimeS = uptimeS
        self.providerPreset = providerPreset
        self.baseUrl = baseUrl
        self.model = model
        self.modelCount = modelCount
        self.activeRuns = activeRuns
    }
}

public struct ChatModelsResponse: Codable, Equatable {
    public let models: [String]
    public let preset: String
    public let baseUrl: String
    public let model: String

    public init(models: [String] = [], preset: String = "", baseUrl: String = "", model: String = "") {
        self.models = models
        self.preset = preset
        self.baseUrl = baseUrl
        self.model = model
    }
}

public struct ChatToolListResponse: Codable, Equatable {
    public let tools: [ChatToolDefinition]
}

public struct ChatThreadListResponse: Codable, Equatable {
    public let threads: [ChatThread]
}

// MARK: - Request bodies

public struct ChatThreadCreateRequest: Codable, Equatable {
    public var title: String
    public var workspacePath: String?
    public var modelId: String?
    public var reasoningEffort: ChatReasoningEffort?
    public var systemPrompt: String?
    public var ragConfig: ThreadRagConfig?

    public init(
        title: String = "New chat",
        workspacePath: String? = nil,
        modelId: String? = nil,
        reasoningEffort: ChatReasoningEffort? = nil,
        systemPrompt: String? = nil,
        ragConfig: ThreadRagConfig? = nil
    ) {
        self.title = title
        self.workspacePath = workspacePath
        self.modelId = modelId
        self.reasoningEffort = reasoningEffort
        self.systemPrompt = systemPrompt
        self.ragConfig = ragConfig
    }
}

public struct ChatThreadPatchRequest: Codable, Equatable {
    public var title: String?
    public var workspacePath: String?
    public var modelId: String?
    public var reasoningEffort: ChatReasoningEffort?
    public var systemPrompt: String?
    public var ragConfig: ThreadRagConfig?

    public init(
        title: String? = nil,
        workspacePath: String? = nil,
        modelId: String? = nil,
        reasoningEffort: ChatReasoningEffort? = nil,
        systemPrompt: String? = nil,
        ragConfig: ThreadRagConfig? = nil
    ) {
        self.title = title
        self.workspacePath = workspacePath
        self.modelId = modelId
        self.reasoningEffort = reasoningEffort
        self.systemPrompt = systemPrompt
        self.ragConfig = ragConfig
    }
}

/// Mirrors `TurnContextPatchRequest`: change what the model receives for one turn.
public struct ChatTurnContextPatchRequest: Codable, Equatable {
    public var excluded: Bool?
    public var overrideText: String?
    public var clearOverride: Bool
    public var reset: Bool

    public init(excluded: Bool? = nil, overrideText: String? = nil, clearOverride: Bool = false, reset: Bool = false) {
        self.excluded = excluded
        self.overrideText = overrideText
        self.clearOverride = clearOverride
        self.reset = reset
    }
}

public struct ChatForkRequest: Codable, Equatable {
    public let fromTurnId: String
    /// false: copy only the turns before `fromTurnId` so it can be re-sent.
    public var includeTarget: Bool
    public var title: String?

    public init(fromTurnId: String, includeTarget: Bool = true, title: String? = nil) {
        self.fromTurnId = fromTurnId
        self.includeTarget = includeTarget
        self.title = title
    }
}

public struct ChatSendMessageRequest: Codable, Equatable {
    public let content: String
    public var modelId: String?
    public var reasoningEffort: ChatReasoningEffort?
    public var workspacePath: String?
    /// One-message creativity override (Learn experiments); never saved app-wide.
    public var temperature: Double?

    public init(
        content: String,
        modelId: String? = nil,
        reasoningEffort: ChatReasoningEffort? = nil,
        workspacePath: String? = nil,
        temperature: Double? = nil
    ) {
        self.content = content
        self.modelId = modelId
        self.reasoningEffort = reasoningEffort
        self.workspacePath = workspacePath
        self.temperature = temperature
    }
}

public struct ChatApprovalRequest: Codable, Equatable {
    public let toolCallId: String
    public let decision: ChatApprovalDecision

    public init(toolCallId: String, decision: ChatApprovalDecision) {
        self.toolCallId = toolCallId
        self.decision = decision
    }
}

public struct ChatToolPolicyUpdateRequest: Codable, Equatable {
    public var toolName: String?
    public var policy: ChatToolPolicy?
    public var policies: [String: ChatToolPolicy]?

    public init(toolName: String? = nil, policy: ChatToolPolicy? = nil) {
        self.toolName = toolName
        self.policy = policy
        self.policies = nil
    }

    public init(policies: [String: ChatToolPolicy]) {
        self.toolName = nil
        self.policy = nil
        self.policies = policies
    }
}

// MARK: - Stream events

public struct ChatRunStarted: Codable, Equatable {
    public let runId: String
    public let threadId: String
    public let turnId: String
    public let modelId: String
}

public struct ChatTurnStarted: Codable, Equatable {
    public let runId: String
    public let turnId: String
    public let modelId: String
    public let step: Int
}

public struct ChatRagRetrievedEvent: Codable, Equatable, Sendable {
    public let runId: String
    public let collectionId: String
    public let query: String
    public let citations: [RagCitation]
    public let usedTokens: Int
    public let maxContextTokens: Int?
    public let timingMs: [String: Double]
    public let lexicalOnly: Bool

    public init(
        runId: String,
        collectionId: String,
        query: String = "",
        citations: [RagCitation] = [],
        usedTokens: Int = 0,
        maxContextTokens: Int? = nil,
        timingMs: [String: Double] = [:],
        lexicalOnly: Bool = false
    ) {
        self.runId = runId
        self.collectionId = collectionId
        self.query = query
        self.citations = citations
        self.usedTokens = usedTokens
        self.maxContextTokens = maxContextTokens
        self.timingMs = timingMs
        self.lexicalOnly = lexicalOnly
    }

    private enum CodingKeys: String, CodingKey {
        case runId
        case collectionId
        case query
        case citations
        case usedTokens
        case maxContextTokens
        case timingMs
        case lexicalOnly
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.runId = try container.decodeIfPresent(String.self, forKey: .runId) ?? ""
        self.collectionId = try container.decode(String.self, forKey: .collectionId)
        self.query = try container.decodeIfPresent(String.self, forKey: .query) ?? ""
        self.citations = try container.decodeIfPresent([RagCitation].self, forKey: .citations) ?? []
        self.usedTokens = try container.decodeIfPresent(Int.self, forKey: .usedTokens) ?? 0
        self.maxContextTokens = try container.decodeIfPresent(Int.self, forKey: .maxContextTokens)
        self.timingMs = try container.decodeIfPresent([String: Double].self, forKey: .timingMs) ?? [:]
        self.lexicalOnly = try container.decodeIfPresent(Bool.self, forKey: .lexicalOnly) ?? false
    }

    public var turnMeta: RagTurnMeta {
        RagTurnMeta(
            collectionId: collectionId,
            query: query,
            usedTokens: usedTokens,
            maxContextTokens: maxContextTokens,
            timingMs: timingMs,
            lexicalOnly: lexicalOnly
        )
    }
}

public struct ChatReasoningDelta: Codable, Equatable {
    public let runId: String
    public let text: String
    public let provenance: ChatReasoningProvenance
    public let step: Int
}

public struct ChatContentDelta: Codable, Equatable {
    public let runId: String
    public let text: String
    public let step: Int
}

public struct ChatToolCallStarted: Codable, Equatable {
    public let runId: String
    public let callId: String
    public let toolName: String
    public let arguments: [String: JSONValue]
    public let riskLevel: ChatToolRiskLevel
    public let step: Int
}

public struct ChatToolApprovalRequired: Codable, Equatable {
    public let runId: String
    public let callId: String
    public let toolName: String
    public let arguments: [String: JSONValue]
    public let riskLevel: ChatToolRiskLevel
    public let approvalMetadata: [String: JSONValue]
    public let step: Int
}

public struct ChatToolResult: Codable, Equatable {
    public let runId: String
    public let callId: String
    public let toolName: String
    public let outputText: String
    public let isError: Bool
    public let durationMs: Int?
    public let approvalStatus: ChatApprovalStatus
    public let step: Int
}

public struct ChatMetricsEvent: Codable, Equatable {
    public let runId: String
    public let metrics: ChatRunMetrics
    public let step: Int
}

public struct ChatTurnCompleted: Codable, Equatable {
    public let runId: String
    public let turnId: String
    public let content: String
    public let reasoning: ChatReasoningBlock
    public let status: ChatTurnStatus
    public let stopReason: String
    public let steps: Int
    public let toolCalls: [ChatToolCallRecord]
    public let metrics: ChatRunMetrics
    public let ragCitations: [RagCitation]
    public let ragMeta: RagTurnMeta?

    public init(
        runId: String,
        turnId: String,
        content: String,
        reasoning: ChatReasoningBlock,
        status: ChatTurnStatus,
        stopReason: String,
        steps: Int,
        toolCalls: [ChatToolCallRecord],
        metrics: ChatRunMetrics,
        ragCitations: [RagCitation] = [],
        ragMeta: RagTurnMeta? = nil
    ) {
        self.runId = runId
        self.turnId = turnId
        self.content = content
        self.reasoning = reasoning
        self.status = status
        self.stopReason = stopReason
        self.steps = steps
        self.toolCalls = toolCalls
        self.metrics = metrics
        self.ragCitations = ragCitations
        self.ragMeta = ragMeta
    }

    private enum CodingKeys: String, CodingKey {
        case runId
        case turnId
        case content
        case reasoning
        case status
        case stopReason
        case steps
        case toolCalls
        case metrics
        case ragCitations
        case ragMeta
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.runId = try container.decode(String.self, forKey: .runId)
        self.turnId = try container.decode(String.self, forKey: .turnId)
        self.content = try container.decodeIfPresent(String.self, forKey: .content) ?? ""
        self.reasoning = try container.decodeIfPresent(ChatReasoningBlock.self, forKey: .reasoning) ?? ChatReasoningBlock()
        self.status = try container.decodeIfPresent(ChatTurnStatus.self, forKey: .status) ?? .completed
        self.stopReason = try container.decodeIfPresent(String.self, forKey: .stopReason) ?? "completed"
        self.steps = try container.decodeIfPresent(Int.self, forKey: .steps) ?? 1
        self.toolCalls = try container.decodeIfPresent([ChatToolCallRecord].self, forKey: .toolCalls) ?? []
        self.metrics = try container.decodeIfPresent(ChatRunMetrics.self, forKey: .metrics) ?? ChatRunMetrics()
        self.ragCitations = try container.decodeIfPresent([RagCitation].self, forKey: .ragCitations) ?? []
        self.ragMeta = try container.decodeIfPresent(RagTurnMeta.self, forKey: .ragMeta)
    }
}

public struct ChatErrorEvent: Codable, Equatable {
    public let runId: String
    public let code: String
    public let message: String
    public let step: Int
}

public struct ChatCancelled: Codable, Equatable {
    public let runId: String
    public let reason: String
}

/// One decoded SSE event. Decoding failure is represented by the absence of a
/// value (nil), never by a fabricated event; unknown event names stay visible as
/// `.unknown` so a new daemon feature is surfaced rather than silently dropped.
public enum ChatStreamEvent: Equatable {
    case runStarted(ChatRunStarted)
    case turnStarted(ChatTurnStarted)
    case ragRetrieved(ChatRagRetrievedEvent)
    case reasoningDelta(ChatReasoningDelta)
    case contentDelta(ChatContentDelta)
    case toolCallStarted(ChatToolCallStarted)
    case toolApprovalRequired(ChatToolApprovalRequired)
    case toolResult(ChatToolResult)
    case metrics(ChatMetricsEvent)
    case turnCompleted(ChatTurnCompleted)
    case error(ChatErrorEvent)
    case cancelled(ChatCancelled)
    case unknown(type: String)

    /// Decode one `event:` / `data:` frame pair. Returns nil when the JSON data
    /// does not match the event's declared payload shape.
    public static func decode(eventName: String, data: String) -> ChatStreamEvent? {
        guard let bytes = data.data(using: .utf8) else { return nil }
        let decoder = ChatJSON.decoder()
        do {
            switch eventName {
            case ChatEventType.runStarted.rawValue:
                return .runStarted(try decoder.decode(ChatRunStarted.self, from: bytes))
            case ChatEventType.turnStarted.rawValue:
                return .turnStarted(try decoder.decode(ChatTurnStarted.self, from: bytes))
            case ChatEventType.ragRetrieved.rawValue:
                return .ragRetrieved(try decoder.decode(ChatRagRetrievedEvent.self, from: bytes))
            case ChatEventType.reasoningDelta.rawValue:
                return .reasoningDelta(try decoder.decode(ChatReasoningDelta.self, from: bytes))
            case ChatEventType.contentDelta.rawValue:
                return .contentDelta(try decoder.decode(ChatContentDelta.self, from: bytes))
            case ChatEventType.toolCallStarted.rawValue:
                return .toolCallStarted(try decoder.decode(ChatToolCallStarted.self, from: bytes))
            case ChatEventType.toolApprovalRequired.rawValue:
                return .toolApprovalRequired(
                    try decoder.decode(ChatToolApprovalRequired.self, from: bytes)
                )
            case ChatEventType.toolResult.rawValue:
                return .toolResult(try decoder.decode(ChatToolResult.self, from: bytes))
            case ChatEventType.metrics.rawValue:
                return .metrics(try decoder.decode(ChatMetricsEvent.self, from: bytes))
            case ChatEventType.turnCompleted.rawValue:
                return .turnCompleted(try decoder.decode(ChatTurnCompleted.self, from: bytes))
            case ChatEventType.error.rawValue:
                return .error(try decoder.decode(ChatErrorEvent.self, from: bytes))
            case ChatEventType.cancelled.rawValue:
                return .cancelled(try decoder.decode(ChatCancelled.self, from: bytes))
            default:
                return .unknown(type: eventName)
            }
        } catch {
            return nil
        }
    }
}

// MARK: - Presentation helpers

/// Deterministic duration / relative-time labels for thread rows and turn cards.
public enum ChatTimeFormat {
    public static func duration(ms: Double?) -> String {
        guard let ms, ms >= 0 else { return "—" }
        if ms < 1_000 {
            return "\(Int(ms))ms"
        }
        return String(format: "%.1fs", ms / 1_000)
    }

    public static func relativeLabel(nowMs: Int, createdAtMs: Int) -> String {
        guard createdAtMs > 0 else { return "just now" }
        let seconds = Double(max(0, nowMs - createdAtMs)) / 1_000
        if seconds < 60 { return "just now" }
        let minutes = Int(seconds / 60)
        if minutes < 60 { return "\(minutes)m ago" }
        let hours = minutes / 60
        if hours < 24 { return "\(hours)h ago" }
        let days = hours / 24
        if days < 7 { return "\(days)d ago" }
        let date = Date(timeIntervalSince1970: Double(createdAtMs) / 1_000)
        let formatter = DateFormatter()
        formatter.dateStyle = .short
        formatter.timeStyle = .none
        return formatter.string(from: date)
    }
}

// MARK: - Thread context preview ("what the model sees next")
//
// Mirrors `ContextSegment`, `ContextWindowInfo` and `ThreadContextPreview` in
// `engine/pip_chat/contracts.py`. Sizes are a ≈4-characters-per-token estimate
// (`estimate_method == "chars_div_4"`); the only measured number is
// `last_measured_prompt_tokens`, reported by the model server for a past reply.

public enum ChatContextSegmentKind: String, Codable, CaseIterable, Sendable {
    case instructions
    case message
    case tools
    case documents
}

public struct ChatContextSegment: Codable, Equatable, Identifiable, Sendable {
    public let kind: ChatContextSegmentKind
    public let label: String
    public let role: String
    public let turnId: String?
    public let chars: Int
    public let estimatedTokens: Int
    public let preview: String
    public let detail: String
    /// The full text the model receives for this piece (tool schemas as JSON).
    public let text: String
    /// Left out of the next request by the user.
    public let excluded: Bool
    /// The model gets edited text; `originalText` is the transcript's version.
    public let edited: Bool
    public let originalText: String

    public var id: String { turnId ?? "\(kind.rawValue):\(label)" }

    public init(
        kind: ChatContextSegmentKind,
        label: String,
        role: String = "",
        turnId: String? = nil,
        chars: Int = 0,
        estimatedTokens: Int = 0,
        preview: String = "",
        detail: String = "",
        text: String = "",
        excluded: Bool = false,
        edited: Bool = false,
        originalText: String = ""
    ) {
        self.kind = kind
        self.label = label
        self.role = role
        self.turnId = turnId
        self.chars = chars
        self.estimatedTokens = estimatedTokens
        self.preview = preview
        self.detail = detail
        self.text = text
        self.excluded = excluded
        self.edited = edited
        self.originalText = originalText
    }

    private enum CodingKeys: String, CodingKey {
        case kind, label, role, turnId, chars, estimatedTokens, preview, detail
        case text, excluded, edited, originalText
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.kind = try container.decode(ChatContextSegmentKind.self, forKey: .kind)
        self.label = try container.decodeIfPresent(String.self, forKey: .label) ?? ""
        self.role = try container.decodeIfPresent(String.self, forKey: .role) ?? ""
        self.turnId = try container.decodeIfPresent(String.self, forKey: .turnId)
        self.chars = try container.decodeIfPresent(Int.self, forKey: .chars) ?? 0
        self.estimatedTokens = try container.decodeIfPresent(Int.self, forKey: .estimatedTokens) ?? 0
        self.preview = try container.decodeIfPresent(String.self, forKey: .preview) ?? ""
        self.detail = try container.decodeIfPresent(String.self, forKey: .detail) ?? ""
        self.text = try container.decodeIfPresent(String.self, forKey: .text) ?? ""
        self.excluded = try container.decodeIfPresent(Bool.self, forKey: .excluded) ?? false
        self.edited = try container.decodeIfPresent(Bool.self, forKey: .edited) ?? false
        self.originalText = try container.decodeIfPresent(String.self, forKey: .originalText) ?? ""
    }
}

public struct ChatContextWindowInfo: Codable, Equatable, Sendable {
    public let modelMaxTokens: Int?
    public let runtimeTokens: Int?
    public let source: String
    public let note: String

    public init(
        modelMaxTokens: Int? = nil,
        runtimeTokens: Int? = nil,
        source: String = "unknown",
        note: String = ""
    ) {
        self.modelMaxTokens = modelMaxTokens
        self.runtimeTokens = runtimeTokens
        self.source = source
        self.note = note
    }

    private enum CodingKeys: String, CodingKey {
        case modelMaxTokens, runtimeTokens, source, note
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.modelMaxTokens = try container.decodeIfPresent(Int.self, forKey: .modelMaxTokens)
        self.runtimeTokens = try container.decodeIfPresent(Int.self, forKey: .runtimeTokens)
        self.source = try container.decodeIfPresent(String.self, forKey: .source) ?? "unknown"
        self.note = try container.decodeIfPresent(String.self, forKey: .note) ?? ""
    }

    /// The window the server actually uses when it says so, else the model's maximum.
    public var effectiveTokens: Int? { runtimeTokens ?? modelMaxTokens }
}

/// Mirrors `ModelMemoryInfo`: whether the model is loaded in the local
/// server's memory now (loopback Ollama `/api/ps` only; nil = can't say).
public struct ChatModelMemoryInfo: Codable, Equatable, Sendable {
    public let loaded: Bool?
    public let sizeBytes: Int?
    public let gpuBytes: Int?
    /// Apple Metal's reusable buffer cache in Pip's MLX worker (local MLX only).
    public let cacheBytes: Int?
    public let contextTokens: Int?
    public let expiresAt: String?
    /// True when Pip's runner re-reads the whole chat every message.
    public let rereadsWholeChat: Bool
    public let source: String
    public let note: String

    public init(
        loaded: Bool? = nil,
        sizeBytes: Int? = nil,
        gpuBytes: Int? = nil,
        cacheBytes: Int? = nil,
        contextTokens: Int? = nil,
        expiresAt: String? = nil,
        rereadsWholeChat: Bool = false,
        source: String = "unknown",
        note: String = ""
    ) {
        self.loaded = loaded
        self.sizeBytes = sizeBytes
        self.gpuBytes = gpuBytes
        self.cacheBytes = cacheBytes
        self.contextTokens = contextTokens
        self.expiresAt = expiresAt
        self.rereadsWholeChat = rereadsWholeChat
        self.source = source
        self.note = note
    }

    private enum CodingKeys: String, CodingKey {
        case loaded, sizeBytes, gpuBytes, cacheBytes, contextTokens, expiresAt, rereadsWholeChat, source, note
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        loaded = try container.decodeIfPresent(Bool.self, forKey: .loaded)
        sizeBytes = try container.decodeIfPresent(Int.self, forKey: .sizeBytes)
        gpuBytes = try container.decodeIfPresent(Int.self, forKey: .gpuBytes)
        cacheBytes = try container.decodeIfPresent(Int.self, forKey: .cacheBytes)
        rereadsWholeChat = try container.decodeIfPresent(Bool.self, forKey: .rereadsWholeChat) ?? false
        contextTokens = try container.decodeIfPresent(Int.self, forKey: .contextTokens)
        expiresAt = try container.decodeIfPresent(String.self, forKey: .expiresAt)
        source = try container.decodeIfPresent(String.self, forKey: .source) ?? "unknown"
        note = try container.decodeIfPresent(String.self, forKey: .note) ?? ""
    }
}

public struct ChatContextPreview: Codable, Equatable, Sendable {
    public let threadId: String
    public let modelId: String
    public let instructionsSource: String
    public let estimateMethod: String
    public let segments: [ChatContextSegment]
    public let totalEstimatedTokens: Int
    public let lastMeasuredPromptTokens: Int?
    public let lastMeasuredTurnId: String?
    public let lastMeasuredMultiStep: Bool
    public let lastCachedPromptTokens: Int?
    public let window: ChatContextWindowInfo
    public let memory: ChatModelMemoryInfo
    public let notIncluded: [String]
    /// The exact messages + tool definitions the next request starts from (JSON).
    public let rawRequest: String

    public init(
        threadId: String,
        modelId: String = "",
        instructionsSource: String = "none",
        estimateMethod: String = "chars_div_4",
        segments: [ChatContextSegment] = [],
        totalEstimatedTokens: Int = 0,
        lastMeasuredPromptTokens: Int? = nil,
        lastMeasuredTurnId: String? = nil,
        lastMeasuredMultiStep: Bool = false,
        lastCachedPromptTokens: Int? = nil,
        window: ChatContextWindowInfo = ChatContextWindowInfo(),
        memory: ChatModelMemoryInfo = ChatModelMemoryInfo(),
        notIncluded: [String] = [],
        rawRequest: String = ""
    ) {
        self.rawRequest = rawRequest
        self.threadId = threadId
        self.modelId = modelId
        self.instructionsSource = instructionsSource
        self.estimateMethod = estimateMethod
        self.segments = segments
        self.totalEstimatedTokens = totalEstimatedTokens
        self.lastMeasuredPromptTokens = lastMeasuredPromptTokens
        self.lastMeasuredTurnId = lastMeasuredTurnId
        self.lastMeasuredMultiStep = lastMeasuredMultiStep
        self.lastCachedPromptTokens = lastCachedPromptTokens
        self.window = window
        self.memory = memory
        self.notIncluded = notIncluded
    }

    private enum CodingKeys: String, CodingKey {
        case threadId, modelId, instructionsSource, estimateMethod, segments
        case totalEstimatedTokens, lastMeasuredPromptTokens, lastMeasuredTurnId
        case lastMeasuredMultiStep, lastCachedPromptTokens, window, memory, notIncluded, rawRequest
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.threadId = try container.decode(String.self, forKey: .threadId)
        self.modelId = try container.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        self.instructionsSource = try container.decodeIfPresent(String.self, forKey: .instructionsSource) ?? "none"
        self.estimateMethod = try container.decodeIfPresent(String.self, forKey: .estimateMethod) ?? "chars_div_4"
        self.segments = try container.decodeIfPresent([ChatContextSegment].self, forKey: .segments) ?? []
        self.totalEstimatedTokens = try container.decodeIfPresent(Int.self, forKey: .totalEstimatedTokens) ?? 0
        self.lastMeasuredPromptTokens = try container.decodeIfPresent(Int.self, forKey: .lastMeasuredPromptTokens)
        self.lastMeasuredTurnId = try container.decodeIfPresent(String.self, forKey: .lastMeasuredTurnId)
        self.lastMeasuredMultiStep = try container.decodeIfPresent(Bool.self, forKey: .lastMeasuredMultiStep) ?? false
        self.lastCachedPromptTokens = try container.decodeIfPresent(Int.self, forKey: .lastCachedPromptTokens)
        self.window = try container.decodeIfPresent(ChatContextWindowInfo.self, forKey: .window) ?? ChatContextWindowInfo()
        self.memory = try container.decodeIfPresent(ChatModelMemoryInfo.self, forKey: .memory) ?? ChatModelMemoryInfo()
        self.rawRequest = try container.decodeIfPresent(String.self, forKey: .rawRequest) ?? ""
        self.notIncluded = try container.decodeIfPresent([String].self, forKey: .notIncluded) ?? []
    }
}

/// Pure presentation of a context preview plus the unsent composer draft.
/// Unit-tested in `PipChatContextTests`; never invents a number the engine
/// did not report.
public struct ChatContextBudget: Equatable, Sendable {
    public let estimatedTokens: Int
    public let draftTokens: Int
    public let windowTokens: Int?

    public init(preview: ChatContextPreview?, draft: String) {
        let draftChars = draft.trimmingCharacters(in: .whitespacesAndNewlines).count
        self.draftTokens = ChatContextBudget.estimate(chars: draftChars)
        self.estimatedTokens = (preview?.totalEstimatedTokens ?? 0) + draftTokens
        self.windowTokens = preview?.window.effectiveTokens
    }

    /// ≈4 characters per token, rounded up — the engine's `estimate_tokens`.
    public static func estimate(chars: Int) -> Int {
        chars <= 0 ? 0 : (chars + 3) / 4
    }

    /// Share of the window in use, 0…1, or nil when the window is unknown.
    public var fraction: Double? {
        guard let windowTokens, windowTokens > 0 else { return nil }
        return min(1, Double(estimatedTokens) / Double(windowTokens))
    }

    public var isNearlyFull: Bool { (fraction ?? 0) >= 0.8 }

    /// Short label for the composer meter: "12%" or "≈1.2k".
    public var shortLabel: String {
        if let fraction {
            let percent = Int((fraction * 100).rounded())
            return estimatedTokens > 0 && percent == 0 ? "<1%" : "\(percent)%"
        }
        return "≈\(ChatContextBudget.compact(estimatedTokens))"
    }

    public static func compact(_ tokens: Int) -> String {
        if tokens >= 10_000 { return "\(tokens / 1_000)k" }
        if tokens >= 1_000 {
            return String(format: "%.1fk", Double(tokens) / 1_000)
        }
        return "\(tokens)"
    }
}
