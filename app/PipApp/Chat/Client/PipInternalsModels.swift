// Pip v2 · P3·2 White-box MLX internals wire models (`POST /v1/labs/internals/*`).
//
// Mirrors `engine/pip_workbenches/session/mlx_whitebox.py`. Every response shares
// one envelope (`LabInternalsHeader`: provenance, evidence, architecture, prompt,
// timing, memory, disclosures, lease) plus an operation payload; the generic
// `LabInternalsResult` decodes both from the same JSON object and exposes the
// payload fields through dynamic member lookup. Explicit snake_case keys and the
// plain `LabDecoderJSON` coders are used so map keys (layer indices in steering
// norms) are never rewritten.

import Foundation
import PipSchema

// MARK: - Operations

/// The four white-box probes (raw values mirror Python `INTERNALS_OPERATIONS`).
public enum LabInternalsOperation: String, Codable, CaseIterable, Identifiable, Sendable {
    case tokenize = "tokenize"
    case logitLens = "logit_lens"
    case steer = "steer"
    case saliency = "saliency"

    public var id: String { rawValue }

    /// Daemon route under `/v1/labs/internals/`.
    public var path: String {
        switch self {
        case .tokenize: return "/v1/labs/internals/tokenize"
        case .logitLens: return "/v1/labs/internals/logit-lens"
        case .steer: return "/v1/labs/internals/steer"
        case .saliency: return "/v1/labs/internals/saliency"
        }
    }

    public var title: String {
        switch self {
        case .tokenize: return "Tokenizer & Embeddings"
        case .logitLens: return "Logit Lens"
        case .steer: return "Activation Steering"
        case .saliency: return "Gradient Saliency"
        }
    }
}

// MARK: - Requests

public struct LabInternalsTokenizeRequest: Codable, Equatable, Sendable {
    public var modelId: String?
    public var prompt: String
    public var systemPrompt: String?
    public var useChatTemplate: Bool
    public var enableThinking: Bool
    public var includeEmbeddingNorms: Bool

    public init(
        modelId: String? = nil,
        prompt: String,
        systemPrompt: String? = nil,
        useChatTemplate: Bool = false,
        enableThinking: Bool = false,
        includeEmbeddingNorms: Bool = true
    ) {
        self.modelId = modelId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.useChatTemplate = useChatTemplate
        self.enableThinking = enableThinking
        self.includeEmbeddingNorms = includeEmbeddingNorms
    }

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case prompt
        case systemPrompt = "system_prompt"
        case useChatTemplate = "use_chat_template"
        case enableThinking = "enable_thinking"
        case includeEmbeddingNorms = "include_embedding_norms"
    }
}

public struct LabInternalsLogitLensRequest: Codable, Equatable, Sendable {
    public var modelId: String?
    public var prompt: String
    public var systemPrompt: String?
    public var useChatTemplate: Bool
    public var enableThinking: Bool
    public var topK: Int
    public var layers: [Int]?
    public var layerStride: Int
    /// `"last"` or `"all"` (the trailing `maxPositions` positions).
    public var positions: String
    public var maxPositions: Int
    public var includeEmbeddings: Bool
    public var targetToken: String?
    public var targetTokenId: Int?

    public init(
        modelId: String? = nil,
        prompt: String,
        systemPrompt: String? = nil,
        useChatTemplate: Bool = false,
        enableThinking: Bool = false,
        topK: Int = 5,
        layers: [Int]? = nil,
        layerStride: Int = 1,
        positions: String = "last",
        maxPositions: Int = 32,
        includeEmbeddings: Bool = true,
        targetToken: String? = nil,
        targetTokenId: Int? = nil
    ) {
        self.modelId = modelId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.useChatTemplate = useChatTemplate
        self.enableThinking = enableThinking
        self.topK = topK
        self.layers = layers
        self.layerStride = layerStride
        self.positions = positions
        self.maxPositions = maxPositions
        self.includeEmbeddings = includeEmbeddings
        self.targetToken = targetToken
        self.targetTokenId = targetTokenId
    }

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case prompt
        case systemPrompt = "system_prompt"
        case useChatTemplate = "use_chat_template"
        case enableThinking = "enable_thinking"
        case topK = "top_k"
        case layers
        case layerStride = "layer_stride"
        case positions
        case maxPositions = "max_positions"
        case includeEmbeddings = "include_embeddings"
        case targetToken = "target_token"
        case targetTokenId = "target_token_id"
    }
}

public struct LabInternalsSteerRequest: Codable, Equatable, Sendable {
    public var modelId: String?
    public var prompt: String
    public var systemPrompt: String?
    public var useChatTemplate: Bool
    public var enableThinking: Bool
    public var layers: [Int]
    public var alpha: Double
    /// `"contrastive"` or `"custom"`.
    public var vectorMode: String
    public var positivePrompts: [String]
    public var negativePrompts: [String]
    /// `"last"` or `"mean"`.
    public var contrastPosition: String
    public var customVector: [Double]?
    public var normalize: Bool
    /// `"all"` or `"last"`.
    public var injectPositions: String
    public var maxNewTokens: Int
    public var topK: Int
    public var targetTokens: [String]

    public init(
        modelId: String? = nil,
        prompt: String,
        systemPrompt: String? = nil,
        useChatTemplate: Bool = false,
        enableThinking: Bool = false,
        layers: [Int],
        alpha: Double = 4.0,
        vectorMode: String = "contrastive",
        positivePrompts: [String] = [],
        negativePrompts: [String] = [],
        contrastPosition: String = "last",
        customVector: [Double]? = nil,
        normalize: Bool = false,
        injectPositions: String = "all",
        maxNewTokens: Int = 24,
        topK: Int = 8,
        targetTokens: [String] = []
    ) {
        self.modelId = modelId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.useChatTemplate = useChatTemplate
        self.enableThinking = enableThinking
        self.layers = layers
        self.alpha = alpha
        self.vectorMode = vectorMode
        self.positivePrompts = positivePrompts
        self.negativePrompts = negativePrompts
        self.contrastPosition = contrastPosition
        self.customVector = customVector
        self.normalize = normalize
        self.injectPositions = injectPositions
        self.maxNewTokens = maxNewTokens
        self.topK = topK
        self.targetTokens = targetTokens
    }

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case prompt
        case systemPrompt = "system_prompt"
        case useChatTemplate = "use_chat_template"
        case enableThinking = "enable_thinking"
        case layers
        case alpha
        case vectorMode = "vector_mode"
        case positivePrompts = "positive_prompts"
        case negativePrompts = "negative_prompts"
        case contrastPosition = "contrast_position"
        case customVector = "custom_vector"
        case normalize
        case injectPositions = "inject_positions"
        case maxNewTokens = "max_new_tokens"
        case topK = "top_k"
        case targetTokens = "target_tokens"
    }
}

public struct LabInternalsSaliencyRequest: Codable, Equatable, Sendable {
    public var modelId: String?
    public var prompt: String
    public var systemPrompt: String?
    public var useChatTemplate: Bool
    public var enableThinking: Bool
    public var targetToken: String?
    public var targetTokenId: Int?
    public var foilToken: String?
    public var foilTokenId: Int?
    /// `"logit"` or `"logprob"`.
    public var objective: String
    public var maxSeqLen: Int
    public var topK: Int

    public init(
        modelId: String? = nil,
        prompt: String,
        systemPrompt: String? = nil,
        useChatTemplate: Bool = false,
        enableThinking: Bool = false,
        targetToken: String? = nil,
        targetTokenId: Int? = nil,
        foilToken: String? = nil,
        foilTokenId: Int? = nil,
        objective: String = "logit",
        maxSeqLen: Int = 256,
        topK: Int = 5
    ) {
        self.modelId = modelId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.useChatTemplate = useChatTemplate
        self.enableThinking = enableThinking
        self.targetToken = targetToken
        self.targetTokenId = targetTokenId
        self.foilToken = foilToken
        self.foilTokenId = foilTokenId
        self.objective = objective
        self.maxSeqLen = maxSeqLen
        self.topK = topK
    }

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case prompt
        case systemPrompt = "system_prompt"
        case useChatTemplate = "use_chat_template"
        case enableThinking = "enable_thinking"
        case targetToken = "target_token"
        case targetTokenId = "target_token_id"
        case foilToken = "foil_token"
        case foilTokenId = "foil_token_id"
        case objective
        case maxSeqLen = "max_seq_len"
        case topK = "top_k"
    }
}

// MARK: - Shared envelope

public struct LabInternalsQuantization: Codable, Equatable, Sendable {
    public let bits: Int
    public let groupSize: Int?
    public let mode: String?

    public init(bits: Int, groupSize: Int? = nil, mode: String? = nil) {
        self.bits = bits
        self.groupSize = groupSize
        self.mode = mode
    }

    private enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
        case mode
    }
}

public struct LabInternalsArchitecture: Codable, Equatable, Sendable {
    public let modelType: String
    public let family: String
    public let supportLevel: String
    public let numLayers: Int
    public let hiddenSize: Int
    public let vocabSize: Int
    public let tiedEmbeddings: Bool
    public let finalNorm: String?
    public let finalLogitSoftcap: Double?
    public let embeddingScale: Double?
    public let layerKinds: [String]
    public let layerKindCounts: [String: Int]
    public let quantization: LabInternalsQuantization?
    public let notes: [String]

    public init(
        modelType: String,
        family: String,
        supportLevel: String = "supported",
        numLayers: Int,
        hiddenSize: Int,
        vocabSize: Int,
        tiedEmbeddings: Bool = true,
        finalNorm: String? = "RMSNorm",
        finalLogitSoftcap: Double? = nil,
        embeddingScale: Double? = nil,
        layerKinds: [String] = [],
        layerKindCounts: [String: Int] = [:],
        quantization: LabInternalsQuantization? = nil,
        notes: [String] = []
    ) {
        self.modelType = modelType
        self.family = family
        self.supportLevel = supportLevel
        self.numLayers = numLayers
        self.hiddenSize = hiddenSize
        self.vocabSize = vocabSize
        self.tiedEmbeddings = tiedEmbeddings
        self.finalNorm = finalNorm
        self.finalLogitSoftcap = finalLogitSoftcap
        self.embeddingScale = embeddingScale
        self.layerKinds = layerKinds
        self.layerKindCounts = layerKindCounts
        self.quantization = quantization
        self.notes = notes
    }

    private enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
        case family
        case supportLevel = "support_level"
        case numLayers = "num_layers"
        case hiddenSize = "hidden_size"
        case vocabSize = "vocab_size"
        case tiedEmbeddings = "tied_embeddings"
        case finalNorm = "final_norm"
        case finalLogitSoftcap = "final_logit_softcap"
        case embeddingScale = "embedding_scale"
        case layerKinds = "layer_kinds"
        case layerKindCounts = "layer_kind_counts"
        case quantization
        case notes
    }

    public var summary: String {
        var parts = ["\(family)", "\(numLayers) blocks", "d=\(hiddenSize)", "V=\(vocabSize)"]
        if let quantization { parts.append("\(quantization.bits)-bit") }
        return parts.joined(separator: " · ")
    }
}

public struct LabInternalsPromptInfo: Codable, Equatable, Sendable {
    public let text: String
    public let chatTemplateApplied: Bool
    public let tokenCount: Int
    public let tokenIds: [Int]

    public init(text: String, chatTemplateApplied: Bool, tokenCount: Int, tokenIds: [Int]) {
        self.text = text
        self.chatTemplateApplied = chatTemplateApplied
        self.tokenCount = tokenCount
        self.tokenIds = tokenIds
    }

    private enum CodingKeys: String, CodingKey {
        case text
        case chatTemplateApplied = "chat_template_applied"
        case tokenCount = "token_count"
        case tokenIds = "token_ids"
    }
}

public struct LabInternalsTiming: Codable, Equatable, Sendable {
    public let totalMs: Double

    public init(totalMs: Double) { self.totalMs = totalMs }

    private enum CodingKeys: String, CodingKey {
        case totalMs = "total_ms"
    }
}

public struct LabInternalsMemory: Codable, Equatable, Sendable {
    public let activeBytes: Int
    public let peakBytes: Int
    public let cacheBytes: Int

    public init(activeBytes: Int, peakBytes: Int, cacheBytes: Int) {
        self.activeBytes = activeBytes
        self.peakBytes = peakBytes
        self.cacheBytes = cacheBytes
    }

    private enum CodingKeys: String, CodingKey {
        case activeBytes = "active_bytes"
        case peakBytes = "peak_bytes"
        case cacheBytes = "cache_bytes"
    }
}

public struct LabInternalsLease: Codable, Equatable, Sendable {
    public let leaseId: String
    public let estimatedBytes: Int
    public let evictedOllamaModels: [String]

    public init(leaseId: String, estimatedBytes: Int, evictedOllamaModels: [String] = []) {
        self.leaseId = leaseId
        self.estimatedBytes = estimatedBytes
        self.evictedOllamaModels = evictedOllamaModels
    }

    private enum CodingKeys: String, CodingKey {
        case leaseId = "lease_id"
        case estimatedBytes = "estimated_bytes"
        case evictedOllamaModels = "evicted_ollama_models"
    }
}

/// Envelope shared by every internals response.
public struct LabInternalsHeader: Codable, Equatable, Sendable {
    public let apiVersion: String
    public let operation: LabInternalsOperation
    public let provenance: String
    public let backend: String
    public let evidence: String
    public let modelId: String
    public let adapterPath: String?
    public let adapterScale: Double?
    public let architecture: LabInternalsArchitecture
    public let prompt: LabInternalsPromptInfo
    public let timing: LabInternalsTiming
    public let memory: LabInternalsMemory?
    public let disclosures: [String]
    public let lease: LabInternalsLease?
    public let activeProvider: String?
    public let blackboxActiveProvider: Bool?

    public init(
        apiVersion: String = "p3.2.mlx-whitebox.v1",
        operation: LabInternalsOperation,
        provenance: String,
        backend: String,
        evidence: String,
        modelId: String,
        adapterPath: String? = nil,
        adapterScale: Double? = nil,
        architecture: LabInternalsArchitecture,
        prompt: LabInternalsPromptInfo,
        timing: LabInternalsTiming = LabInternalsTiming(totalMs: 0),
        memory: LabInternalsMemory? = nil,
        disclosures: [String] = [],
        lease: LabInternalsLease? = nil,
        activeProvider: String? = nil,
        blackboxActiveProvider: Bool? = nil
    ) {
        self.apiVersion = apiVersion
        self.operation = operation
        self.provenance = provenance
        self.backend = backend
        self.evidence = evidence
        self.modelId = modelId
        self.adapterPath = adapterPath
        self.adapterScale = adapterScale
        self.architecture = architecture
        self.prompt = prompt
        self.timing = timing
        self.memory = memory
        self.disclosures = disclosures
        self.lease = lease
        self.activeProvider = activeProvider
        self.blackboxActiveProvider = blackboxActiveProvider
    }

    private enum CodingKeys: String, CodingKey {
        case apiVersion = "api_version"
        case operation
        case provenance
        case backend
        case evidence
        case modelId = "model_id"
        case adapterPath = "adapter_path"
        case adapterScale = "adapter_scale"
        case architecture
        case prompt
        case timing
        case memory
        case disclosures
        case lease
        case activeProvider = "active_provider"
        case blackboxActiveProvider = "blackbox_active_provider"
    }

    /// Honest provenance badge (unknown strings degrade to the sample label, never "Live MLX").
    public var provenanceKind: LabProvenanceKind {
        LabProvenanceKind(rawValue: provenance) ?? .sampleFixture
    }

    public var isRealModelEvidence: Bool {
        provenanceKind == .liveMLX && evidence == "real_model"
    }
}

/// Header + operation payload decoded from one JSON object.
@dynamicMemberLookup
public struct LabInternalsResult<Payload: Codable & Equatable & Sendable>: Codable, Equatable, Sendable {
    public let header: LabInternalsHeader
    public let payload: Payload

    public init(header: LabInternalsHeader, payload: Payload) {
        self.header = header
        self.payload = payload
    }

    public init(from decoder: Decoder) throws {
        self.header = try LabInternalsHeader(from: decoder)
        self.payload = try Payload(from: decoder)
    }

    public func encode(to encoder: Encoder) throws {
        try header.encode(to: encoder)
        try payload.encode(to: encoder)
    }

    public subscript<T>(dynamicMember keyPath: KeyPath<Payload, T>) -> T {
        payload[keyPath: keyPath]
    }

    public var provenanceKind: LabProvenanceKind { header.provenanceKind }
    public var modelId: String { header.modelId }
}

public struct LabInternalsTopToken: Codable, Equatable, Identifiable, Sendable {
    public let id: Int
    public let text: String
    public let logit: Double
    public let prob: Double

    public init(id: Int, text: String, logit: Double, prob: Double) {
        self.id = id
        self.text = text
        self.logit = logit
        self.prob = prob
    }
}

// MARK: - Tokenize

public struct LabInternalsToken: Codable, Equatable, Identifiable, Sendable {
    public let index: Int
    public let tokenId: Int
    public let piece: String
    public let text: String
    public let bytesHex: String?
    public let byteLength: Int
    public let charStart: Int?
    public let charEnd: Int?
    public let special: Bool
    public let added: Bool
    public let partialChar: Bool
    public let embeddingL2Norm: Double?

    public var id: Int { index }

    public init(
        index: Int,
        tokenId: Int,
        piece: String,
        text: String,
        bytesHex: String? = nil,
        byteLength: Int = 0,
        charStart: Int? = nil,
        charEnd: Int? = nil,
        special: Bool = false,
        added: Bool = false,
        partialChar: Bool = false,
        embeddingL2Norm: Double? = nil
    ) {
        self.index = index
        self.tokenId = tokenId
        self.piece = piece
        self.text = text
        self.bytesHex = bytesHex
        self.byteLength = byteLength
        self.charStart = charStart
        self.charEnd = charEnd
        self.special = special
        self.added = added
        self.partialChar = partialChar
        self.embeddingL2Norm = embeddingL2Norm
    }

    private enum CodingKeys: String, CodingKey {
        case index
        case tokenId = "id"
        case piece
        case text
        case bytesHex = "bytes_hex"
        case byteLength = "byte_length"
        case charStart = "char_start"
        case charEnd = "char_end"
        case special
        case added
        case partialChar = "partial_char"
        case embeddingL2Norm = "embedding_l2_norm"
    }
}

public struct LabInternalsTokenizerInfo: Codable, Equatable, Sendable {
    public let className: String
    public let wrapper: String?
    public let detokenizer: String?
    public let vocabSize: Int
    public let bosToken: String?
    public let eosTokenIds: [Int]
    public let specialTokenCount: Int
    public let source: String

    public init(
        className: String,
        wrapper: String? = nil,
        detokenizer: String? = nil,
        vocabSize: Int,
        bosToken: String? = nil,
        eosTokenIds: [Int] = [],
        specialTokenCount: Int = 0,
        source: String = ""
    ) {
        self.className = className
        self.wrapper = wrapper
        self.detokenizer = detokenizer
        self.vocabSize = vocabSize
        self.bosToken = bosToken
        self.eosTokenIds = eosTokenIds
        self.specialTokenCount = specialTokenCount
        self.source = source
    }

    private enum CodingKeys: String, CodingKey {
        case className = "class"
        case wrapper
        case detokenizer
        case vocabSize = "vocab_size"
        case bosToken = "bos_token"
        case eosTokenIds = "eos_token_ids"
        case specialTokenCount = "special_token_count"
        case source
    }
}

public struct LabInternalsNormStats: Codable, Equatable, Sendable {
    public let min: Double
    public let max: Double
    public let mean: Double

    public init(min: Double, max: Double, mean: Double) {
        self.min = min
        self.max = max
        self.mean = mean
    }
}

public struct LabInternalsTokenizePayload: Codable, Equatable, Sendable {
    public let tokens: [LabInternalsToken]
    public let tokenCount: Int
    public let charCount: Int
    public let byteCount: Int
    public let addSpecialTokens: Bool
    public let roundtripExact: Bool
    public let bytesConcatExact: Bool
    public let spanMethod: String
    public let tokenizer: LabInternalsTokenizerInfo
    public let embeddingNormStats: LabInternalsNormStats?

    public init(
        tokens: [LabInternalsToken],
        tokenCount: Int,
        charCount: Int,
        byteCount: Int,
        addSpecialTokens: Bool,
        roundtripExact: Bool,
        bytesConcatExact: Bool,
        spanMethod: String,
        tokenizer: LabInternalsTokenizerInfo,
        embeddingNormStats: LabInternalsNormStats? = nil
    ) {
        self.tokens = tokens
        self.tokenCount = tokenCount
        self.charCount = charCount
        self.byteCount = byteCount
        self.addSpecialTokens = addSpecialTokens
        self.roundtripExact = roundtripExact
        self.bytesConcatExact = bytesConcatExact
        self.spanMethod = spanMethod
        self.tokenizer = tokenizer
        self.embeddingNormStats = embeddingNormStats
    }

    private enum CodingKeys: String, CodingKey {
        case tokens
        case tokenCount = "token_count"
        case charCount = "char_count"
        case byteCount = "byte_count"
        case addSpecialTokens = "add_special_tokens"
        case roundtripExact = "roundtrip_exact"
        case bytesConcatExact = "bytes_concat_exact"
        case spanMethod = "span_method"
        case tokenizer
        case embeddingNormStats = "embedding_norm_stats"
    }
}

public typealias LabInternalsTokenizeResponse = LabInternalsResult<LabInternalsTokenizePayload>

// MARK: - Logit lens

public struct LabInternalsLensPosition: Codable, Equatable, Identifiable, Sendable {
    public let position: Int
    public let top: [LabInternalsTopToken]
    public let entropyNats: Double
    public let targetLogit: Double
    public let targetProb: Double
    public let targetRank: Int
    public let klToFinal: Double
    public let top1MatchesFinal: Bool

    public var id: Int { position }

    public init(
        position: Int,
        top: [LabInternalsTopToken],
        entropyNats: Double,
        targetLogit: Double,
        targetProb: Double,
        targetRank: Int,
        klToFinal: Double,
        top1MatchesFinal: Bool
    ) {
        self.position = position
        self.top = top
        self.entropyNats = entropyNats
        self.targetLogit = targetLogit
        self.targetProb = targetProb
        self.targetRank = targetRank
        self.klToFinal = klToFinal
        self.top1MatchesFinal = top1MatchesFinal
    }

    private enum CodingKeys: String, CodingKey {
        case position
        case top
        case entropyNats = "entropy_nats"
        case targetLogit = "target_logit"
        case targetProb = "target_prob"
        case targetRank = "target_rank"
        case klToFinal = "kl_to_final"
        case top1MatchesFinal = "top1_matches_final"
    }
}

public struct LabInternalsLensLayer: Codable, Equatable, Identifiable, Sendable {
    /// Block index, or -1 for the embedding output.
    public let layer: Int
    public let name: String
    public let kind: String
    public let positions: [LabInternalsLensPosition]

    public var id: Int { layer }

    public init(layer: Int, name: String, kind: String, positions: [LabInternalsLensPosition]) {
        self.layer = layer
        self.name = name
        self.kind = kind
        self.positions = positions
    }

    /// Statistics at the last analysed position (the next-token prediction).
    public var last: LabInternalsLensPosition? { positions.last }
}

public struct LabInternalsTargetToken: Codable, Equatable, Sendable {
    public let id: Int
    public let text: String
    public let source: String?

    public init(id: Int, text: String, source: String? = nil) {
        self.id = id
        self.text = text
        self.source = source
    }
}

public struct LabInternalsFinalLayerCheck: Codable, Equatable, Sendable {
    public let maxAbsDiff: Double
    public let top1Match: Bool
    public let tolerance: Double
    public let withinTolerance: Bool
    public let method: String
    public let compared: String

    public init(
        maxAbsDiff: Double,
        top1Match: Bool,
        tolerance: Double,
        withinTolerance: Bool,
        method: String,
        compared: String = ""
    ) {
        self.maxAbsDiff = maxAbsDiff
        self.top1Match = top1Match
        self.tolerance = tolerance
        self.withinTolerance = withinTolerance
        self.method = method
        self.compared = compared
    }

    private enum CodingKeys: String, CodingKey {
        case maxAbsDiff = "max_abs_diff"
        case top1Match = "top1_match"
        case tolerance
        case withinTolerance = "within_tolerance"
        case method
        case compared
    }
}

public struct LabInternalsPositionToken: Codable, Equatable, Identifiable, Sendable {
    public let position: Int
    public let tokenId: Int
    public let text: String

    public var id: Int { position }

    public init(position: Int, tokenId: Int, text: String) {
        self.position = position
        self.tokenId = tokenId
        self.text = text
    }

    private enum CodingKeys: String, CodingKey {
        case position
        case tokenId = "id"
        case text
    }
}

public struct LabInternalsFinalDistribution: Codable, Equatable, Sendable {
    public struct Position: Codable, Equatable, Identifiable, Sendable {
        public let position: Int
        public let top: [LabInternalsTopToken]
        public let entropyNats: Double

        public var id: Int { position }

        public init(position: Int, top: [LabInternalsTopToken], entropyNats: Double) {
            self.position = position
            self.top = top
            self.entropyNats = entropyNats
        }

        private enum CodingKeys: String, CodingKey {
            case position
            case top
            case entropyNats = "entropy_nats"
        }
    }

    public let positions: [Position]

    public init(positions: [Position]) { self.positions = positions }
}

public struct LabInternalsConvergence: Codable, Equatable, Sendable {
    public let firstLayerTop1MatchesFinal: Int?
    public let entropyByLayerLastPosition: [Double]

    public init(firstLayerTop1MatchesFinal: Int?, entropyByLayerLastPosition: [Double]) {
        self.firstLayerTop1MatchesFinal = firstLayerTop1MatchesFinal
        self.entropyByLayerLastPosition = entropyByLayerLastPosition
    }

    private enum CodingKeys: String, CodingKey {
        case firstLayerTop1MatchesFinal = "first_layer_top1_matches_final"
        case entropyByLayerLastPosition = "entropy_by_layer_last_position"
    }
}

public struct LabInternalsLogitLensPayload: Codable, Equatable, Sendable {
    public let positions: [Int]
    public let positionTokens: [LabInternalsPositionToken]
    public let layersAnalyzed: [Int]
    public let layerStride: Int
    public let topK: Int
    public let target: LabInternalsTargetToken
    public let final: LabInternalsFinalDistribution
    public let layers: [LabInternalsLensLayer]
    public let finalLayerCheck: LabInternalsFinalLayerCheck
    public let convergence: LabInternalsConvergence

    public init(
        positions: [Int],
        positionTokens: [LabInternalsPositionToken],
        layersAnalyzed: [Int],
        layerStride: Int,
        topK: Int,
        target: LabInternalsTargetToken,
        final: LabInternalsFinalDistribution,
        layers: [LabInternalsLensLayer],
        finalLayerCheck: LabInternalsFinalLayerCheck,
        convergence: LabInternalsConvergence
    ) {
        self.positions = positions
        self.positionTokens = positionTokens
        self.layersAnalyzed = layersAnalyzed
        self.layerStride = layerStride
        self.topK = topK
        self.target = target
        self.final = final
        self.layers = layers
        self.finalLayerCheck = finalLayerCheck
        self.convergence = convergence
    }

    private enum CodingKeys: String, CodingKey {
        case positions
        case positionTokens = "position_tokens"
        case layersAnalyzed = "layers_analyzed"
        case layerStride = "layer_stride"
        case topK = "top_k"
        case target
        case final
        case layers
        case finalLayerCheck = "final_layer_check"
        case convergence
    }
}

public typealias LabInternalsLogitLensResponse = LabInternalsResult<LabInternalsLogitLensPayload>

// MARK: - Steering

public struct LabInternalsSteerVector: Codable, Equatable, Sendable {
    public let mode: String
    public let normalized: Bool
    public let positiveCount: Int?
    public let negativeCount: Int?
    public let contrastPosition: String?
    public let formula: String?
    public let rawNorms: [String: Double]
    public let appliedNorms: [String: Double]
    public let residualNormReference: [String: Double]

    public init(
        mode: String,
        normalized: Bool = false,
        positiveCount: Int? = nil,
        negativeCount: Int? = nil,
        contrastPosition: String? = nil,
        formula: String? = nil,
        rawNorms: [String: Double] = [:],
        appliedNorms: [String: Double] = [:],
        residualNormReference: [String: Double] = [:]
    ) {
        self.mode = mode
        self.normalized = normalized
        self.positiveCount = positiveCount
        self.negativeCount = negativeCount
        self.contrastPosition = contrastPosition
        self.formula = formula
        self.rawNorms = rawNorms
        self.appliedNorms = appliedNorms
        self.residualNormReference = residualNormReference
    }

    private enum CodingKeys: String, CodingKey {
        case mode
        case normalized
        case positiveCount = "positive_count"
        case negativeCount = "negative_count"
        case contrastPosition = "contrast_position"
        case formula
        case rawNorms = "raw_norms"
        case appliedNorms = "applied_norms"
        case residualNormReference = "residual_norm_reference"
    }
}

public struct LabInternalsSteerRun: Codable, Equatable, Sendable {
    public let top: [LabInternalsTopToken]
    public let tokenIds: [Int]
    public let text: String

    public init(top: [LabInternalsTopToken], tokenIds: [Int], text: String) {
        self.top = top
        self.tokenIds = tokenIds
        self.text = text
    }

    private enum CodingKeys: String, CodingKey {
        case top
        case tokenIds = "token_ids"
        case text
    }
}

public struct LabInternalsTokenShift: Codable, Equatable, Identifiable, Sendable {
    public let text: String
    public let tokenId: Int
    public let tokenText: String
    public let baselineLogit: Double
    public let steeredLogit: Double
    public let delta: Double
    public let baselineProb: Double
    public let steeredProb: Double

    public var id: String { text }

    public init(
        text: String,
        tokenId: Int,
        tokenText: String,
        baselineLogit: Double,
        steeredLogit: Double,
        delta: Double,
        baselineProb: Double,
        steeredProb: Double
    ) {
        self.text = text
        self.tokenId = tokenId
        self.tokenText = tokenText
        self.baselineLogit = baselineLogit
        self.steeredLogit = steeredLogit
        self.delta = delta
        self.baselineProb = baselineProb
        self.steeredProb = steeredProb
    }

    private enum CodingKeys: String, CodingKey {
        case text
        case tokenId = "id"
        case tokenText = "token_text"
        case baselineLogit = "baseline_logit"
        case steeredLogit = "steered_logit"
        case delta
        case baselineProb = "baseline_prob"
        case steeredProb = "steered_prob"
    }
}

public struct LabInternalsLogitShift: Codable, Equatable, Sendable {
    public let maxAbsDelta: Double
    public let klBaselineToSteered: Double
    public let top1Changed: Bool
    public let targets: [LabInternalsTokenShift]

    public init(
        maxAbsDelta: Double,
        klBaselineToSteered: Double,
        top1Changed: Bool,
        targets: [LabInternalsTokenShift] = []
    ) {
        self.maxAbsDelta = maxAbsDelta
        self.klBaselineToSteered = klBaselineToSteered
        self.top1Changed = top1Changed
        self.targets = targets
    }

    private enum CodingKeys: String, CodingKey {
        case maxAbsDelta = "max_abs_delta"
        case klBaselineToSteered = "kl_baseline_to_steered"
        case top1Changed = "top1_changed"
        case targets
    }
}

public struct LabInternalsContinuationDiff: Codable, Equatable, Sendable {
    public let identical: Bool
    public let firstDivergenceIndex: Int?
    public let baselineTokens: Int
    public let steeredTokens: Int

    public init(identical: Bool, firstDivergenceIndex: Int?, baselineTokens: Int, steeredTokens: Int) {
        self.identical = identical
        self.firstDivergenceIndex = firstDivergenceIndex
        self.baselineTokens = baselineTokens
        self.steeredTokens = steeredTokens
    }

    private enum CodingKeys: String, CodingKey {
        case identical
        case firstDivergenceIndex = "first_divergence_index"
        case baselineTokens = "baseline_tokens"
        case steeredTokens = "steered_tokens"
    }
}

public struct LabInternalsParity: Codable, Equatable, Sendable {
    public let checked: Bool
    public let bitExact: Bool
    public let maxAbsDiff: Double
    public let compared: String

    public init(checked: Bool, bitExact: Bool, maxAbsDiff: Double, compared: String = "") {
        self.checked = checked
        self.bitExact = bitExact
        self.maxAbsDiff = maxAbsDiff
        self.compared = compared
    }

    private enum CodingKeys: String, CodingKey {
        case checked
        case bitExact = "bit_exact"
        case maxAbsDiff = "max_abs_diff"
        case compared
    }
}

public struct LabInternalsSteerPayload: Codable, Equatable, Sendable {
    public let layers: [Int]
    public let alpha: Double
    public let injectPositions: String
    public let vector: LabInternalsSteerVector
    public let baseline: LabInternalsSteerRun
    public let steered: LabInternalsSteerRun
    public let logitShift: LabInternalsLogitShift
    public let continuationDiff: LabInternalsContinuationDiff
    public let alphaZeroParity: LabInternalsParity
    public let maxNewTokens: Int
    public let decoding: String

    public init(
        layers: [Int],
        alpha: Double,
        injectPositions: String,
        vector: LabInternalsSteerVector,
        baseline: LabInternalsSteerRun,
        steered: LabInternalsSteerRun,
        logitShift: LabInternalsLogitShift,
        continuationDiff: LabInternalsContinuationDiff,
        alphaZeroParity: LabInternalsParity,
        maxNewTokens: Int,
        decoding: String = "greedy"
    ) {
        self.layers = layers
        self.alpha = alpha
        self.injectPositions = injectPositions
        self.vector = vector
        self.baseline = baseline
        self.steered = steered
        self.logitShift = logitShift
        self.continuationDiff = continuationDiff
        self.alphaZeroParity = alphaZeroParity
        self.maxNewTokens = maxNewTokens
        self.decoding = decoding
    }

    private enum CodingKeys: String, CodingKey {
        case layers
        case alpha
        case injectPositions = "inject_positions"
        case vector
        case baseline
        case steered
        case logitShift = "logit_shift"
        case continuationDiff = "continuation_diff"
        case alphaZeroParity = "alpha_zero_parity"
        case maxNewTokens = "max_new_tokens"
        case decoding
    }
}

public typealias LabInternalsSteerResponse = LabInternalsResult<LabInternalsSteerPayload>

// MARK: - Saliency

public struct LabInternalsSaliencyToken: Codable, Equatable, Identifiable, Sendable {
    public let index: Int
    public let tokenId: Int
    public let text: String
    public let special: Bool
    public let charStart: Int?
    public let charEnd: Int?
    public let gradL2: Double
    public let gradXInput: Double
    public let normalized: Double

    public var id: Int { index }

    public init(
        index: Int,
        tokenId: Int,
        text: String,
        special: Bool = false,
        charStart: Int? = nil,
        charEnd: Int? = nil,
        gradL2: Double,
        gradXInput: Double,
        normalized: Double
    ) {
        self.index = index
        self.tokenId = tokenId
        self.text = text
        self.special = special
        self.charStart = charStart
        self.charEnd = charEnd
        self.gradL2 = gradL2
        self.gradXInput = gradXInput
        self.normalized = normalized
    }

    private enum CodingKeys: String, CodingKey {
        case index
        case tokenId = "id"
        case text
        case special
        case charStart = "char_start"
        case charEnd = "char_end"
        case gradL2 = "grad_l2"
        case gradXInput = "grad_x_input"
        case normalized
    }
}

public struct LabInternalsGradientMeta: Codable, Equatable, Sendable {
    public let wrt: String
    public let dtype: String
    public let quantizedEmbeddingTable: Bool
    public let inputPath: String
    public let linearAttentionPath: String
    public let attentionPath: String
    public let nonfinite: Bool
    public let quantizationDisclosure: String?

    public init(
        wrt: String,
        dtype: String,
        quantizedEmbeddingTable: Bool = false,
        inputPath: String = "",
        linearAttentionPath: String = "n/a",
        attentionPath: String = "native_fused",
        nonfinite: Bool = false,
        quantizationDisclosure: String? = nil
    ) {
        self.wrt = wrt
        self.dtype = dtype
        self.quantizedEmbeddingTable = quantizedEmbeddingTable
        self.inputPath = inputPath
        self.linearAttentionPath = linearAttentionPath
        self.attentionPath = attentionPath
        self.nonfinite = nonfinite
        self.quantizationDisclosure = quantizationDisclosure
    }

    private enum CodingKeys: String, CodingKey {
        case wrt
        case dtype
        case quantizedEmbeddingTable = "quantized_embedding_table"
        case inputPath = "input_path"
        case linearAttentionPath = "linear_attention_path"
        case attentionPath = "attention_path"
        case nonfinite
        case quantizationDisclosure = "quantization_disclosure"
    }
}

public struct LabInternalsSaliencyPayload: Codable, Equatable, Sendable {
    public let target: LabInternalsTargetToken
    public let foil: LabInternalsTargetToken?
    public let objective: String
    public let objectiveValue: Double
    public let modelObjectiveValue: Double
    public let objectiveGap: Double
    public let position: Int
    public let sequenceLength: Int
    public let maxSeqLen: Int
    public let hardCap: Int
    public let tokens: [LabInternalsSaliencyToken]
    public let gradient: LabInternalsGradientMeta
    public let topPredictions: [LabInternalsTopToken]

    public init(
        target: LabInternalsTargetToken,
        foil: LabInternalsTargetToken? = nil,
        objective: String,
        objectiveValue: Double,
        modelObjectiveValue: Double,
        objectiveGap: Double,
        position: Int,
        sequenceLength: Int,
        maxSeqLen: Int,
        hardCap: Int,
        tokens: [LabInternalsSaliencyToken],
        gradient: LabInternalsGradientMeta,
        topPredictions: [LabInternalsTopToken]
    ) {
        self.target = target
        self.foil = foil
        self.objective = objective
        self.objectiveValue = objectiveValue
        self.modelObjectiveValue = modelObjectiveValue
        self.objectiveGap = objectiveGap
        self.position = position
        self.sequenceLength = sequenceLength
        self.maxSeqLen = maxSeqLen
        self.hardCap = hardCap
        self.tokens = tokens
        self.gradient = gradient
        self.topPredictions = topPredictions
    }

    private enum CodingKeys: String, CodingKey {
        case target
        case foil
        case objective
        case objectiveValue = "objective_value"
        case modelObjectiveValue = "model_objective_value"
        case objectiveGap = "objective_gap"
        case position
        case sequenceLength = "sequence_length"
        case maxSeqLen = "max_seq_len"
        case hardCap = "hard_cap"
        case tokens
        case gradient
        case topPredictions = "top_predictions"
    }
}

public typealias LabInternalsSaliencyResponse = LabInternalsResult<LabInternalsSaliencyPayload>

// MARK: - Inspect-in-Internals request

/// A prompt handed from an assistant chat turn to the inline Internals lab.
public struct PipInternalsInspectRequest: Equatable, Sendable {
    public let turnId: String
    public let threadId: String?
    public let prompt: String
    public let systemPrompt: String?
    public let assistantText: String
    public let modelId: String?

    public init(
        turnId: String,
        threadId: String? = nil,
        prompt: String,
        systemPrompt: String? = nil,
        assistantText: String = "",
        modelId: String? = nil
    ) {
        self.turnId = turnId
        self.threadId = threadId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.assistantText = assistantText
        self.modelId = modelId
    }

    /// Build the request for an assistant turn from the thread's turn list: the
    /// prompt is the nearest preceding stored user turn. The probe rebuilds
    /// model input with a chat template and the thread's system prompt. Returns
    /// nil for user turns or when no user turn precedes it.
    public static func from(
        turns: [ChatTurn],
        assistantTurnId: String,
        systemPrompt: String? = nil
    ) -> PipInternalsInspectRequest? {
        guard let index = turns.firstIndex(where: { $0.id == assistantTurnId }) else { return nil }
        let turn = turns[index]
        guard !turn.isUser else { return nil }
        guard let user = turns[..<index].last(where: { $0.isUser }) else { return nil }
        let trimmedSystem = systemPrompt?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        return PipInternalsInspectRequest(
            turnId: turn.id,
            threadId: turn.threadId,
            prompt: user.content,
            systemPrompt: trimmedSystem.isEmpty ? nil : trimmedSystem,
            assistantText: turn.content,
            modelId: turn.modelId.isEmpty ? nil : turn.modelId
        )
    }
}
