// Pip v2 · P3·1 Live decoder trace wire models (`POST /v1/labs/decoder/trace`).
//
// Mirrors `engine/pip_workbenches/decoder/mlx_decoder.py`. The request carries an
// arbitrary JSON-schema grammar and a token-id → bias map, so these types use
// explicit snake_case `CodingKeys` and a plain JSON coder (`LabDecoderJSON`):
// `ChatJSON`'s key strategies would also rewrite dictionary keys inside the
// schema (e.g. `additionalProperties`), silently changing the grammar.

import Foundation
import PipSchema

/// Plain JSON coders for decoder payloads (no key-strategy rewriting).
public enum LabDecoderJSON {
    public static func encoder() -> JSONEncoder {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        return encoder
    }

    public static func decoder() -> JSONDecoder {
        JSONDecoder()
    }
}

// MARK: - Processors

/// Ordered, toggleable logits processors (mirrors Python `PROCESSOR_NAMES`).
public enum LabDecoderProcessorName: String, Codable, CaseIterable, Identifiable, Sendable {
    case repetitionPenalty = "repetition_penalty"
    case frequencyPenalty = "frequency_penalty"
    case logitBias = "logit_bias"
    case grammar = "grammar"
    case temperature = "temperature"
    case topK = "top_k"
    case topP = "top_p"
    case minP = "min_p"
    case typicalP = "typical_p"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .repetitionPenalty: return "Repetition penalty"
        case .frequencyPenalty: return "Frequency penalty"
        case .logitBias: return "Logit bias"
        case .grammar: return "JSON grammar mask"
        case .temperature: return "Temperature"
        case .topK: return "Top-k"
        case .topP: return "Top-p (nucleus)"
        case .minP: return "Min-p"
        case .typicalP: return "Typical-p"
        }
    }

    public var detail: String {
        switch self {
        case .repetitionPenalty:
            return "Divides positive / multiplies negative logits of tokens seen in the context window."
        case .frequencyPenalty:
            return "Subtracts penalty × count for each token in the context window."
        case .logitBias:
            return "Adds an explicit bias to chosen token ids (−100 effectively bans a token)."
        case .grammar:
            return "Exact token mask from the JSON-schema subset; illegal tokens become −∞."
        case .temperature:
            return "Divides logits by T; T = 0 keeps only the argmax (greedy)."
        case .topK:
            return "Keeps the k highest-scoring tokens (ties → lower id)."
        case .topP:
            return "Keeps the smallest set whose cumulative probability ≥ p."
        case .minP:
            return "Keeps tokens with probability ≥ p × max probability."
        case .typicalP:
            return "Keeps locally typical tokens (|−log p − H| ascending) up to mass p."
        }
    }
}

/// One processor in the ordered pipeline with its explicit parameters.
public struct LabDecoderProcessorSpec: Codable, Equatable, Identifiable, Sendable {
    public var name: LabDecoderProcessorName
    public var enabled: Bool
    public var value: Double?
    public var k: Int?
    public var p: Double?
    public var penalty: Double?
    public var contextSize: Int?
    public var biases: [String: Double]?
    public var jsonSchema: JSONValue?

    public var id: String { name.rawValue }

    public init(
        name: LabDecoderProcessorName,
        enabled: Bool = true,
        value: Double? = nil,
        k: Int? = nil,
        p: Double? = nil,
        penalty: Double? = nil,
        contextSize: Int? = nil,
        biases: [String: Double]? = nil,
        jsonSchema: JSONValue? = nil
    ) {
        self.name = name
        self.enabled = enabled
        self.value = value
        self.k = k
        self.p = p
        self.penalty = penalty
        self.contextSize = contextSize
        self.biases = biases
        self.jsonSchema = jsonSchema
    }

    private enum CodingKeys: String, CodingKey {
        case name, enabled, value, k, p, penalty
        case contextSize = "context_size"
        case biases
        case jsonSchema = "json_schema"
    }

    /// The documented default ordered pipeline (mirrors `default_processor_specs`).
    public static func defaultPipeline() -> [LabDecoderProcessorSpec] {
        [
            LabDecoderProcessorSpec(name: .repetitionPenalty, enabled: false, penalty: 1.1, contextSize: 64),
            LabDecoderProcessorSpec(name: .frequencyPenalty, enabled: false, penalty: 0.3, contextSize: 64),
            LabDecoderProcessorSpec(name: .logitBias, enabled: true, biases: [:]),
            LabDecoderProcessorSpec(name: .grammar, enabled: false),
            LabDecoderProcessorSpec(name: .temperature, enabled: true, value: 0.7),
            LabDecoderProcessorSpec(name: .topK, enabled: false, k: 40),
            LabDecoderProcessorSpec(name: .topP, enabled: true, p: 0.95),
            LabDecoderProcessorSpec(name: .minP, enabled: true, p: 0.05),
            LabDecoderProcessorSpec(name: .typicalP, enabled: false, p: 0.9),
        ]
    }
}

/// `POST /v1/labs/decoder/trace` body.
public struct LabDecoderTraceRequest: Codable, Equatable, Sendable {
    public var modelId: String?
    public var prompt: String
    public var systemPrompt: String?
    public var useChatTemplate: Bool
    public var enableThinking: Bool
    public var seed: Int
    public var maxNewTokens: Int
    public var topKTrace: Int
    public var processors: [LabDecoderProcessorSpec]

    public init(
        modelId: String? = nil,
        prompt: String,
        systemPrompt: String? = nil,
        useChatTemplate: Bool = true,
        enableThinking: Bool = false,
        seed: Int = 0,
        maxNewTokens: Int = 32,
        topKTrace: Int = 5,
        processors: [LabDecoderProcessorSpec] = LabDecoderProcessorSpec.defaultPipeline()
    ) {
        self.modelId = modelId
        self.prompt = prompt
        self.systemPrompt = systemPrompt
        self.useChatTemplate = useChatTemplate
        self.enableThinking = enableThinking
        self.seed = seed
        self.maxNewTokens = maxNewTokens
        self.topKTrace = topKTrace
        self.processors = processors
    }

    private enum CodingKeys: String, CodingKey {
        case modelId = "model_id"
        case prompt
        case systemPrompt = "system_prompt"
        case useChatTemplate = "use_chat_template"
        case enableThinking = "enable_thinking"
        case seed
        case maxNewTokens = "max_new_tokens"
        case topKTrace = "top_k_trace"
        case processors
    }
}

// MARK: - Trace response

/// One candidate token in a top-k list (raw or after a processor stage).
public struct LabDecoderCandidate: Codable, Equatable, Identifiable, Sendable {
    public let tokenId: Int
    public let text: String
    public let logit: Double
    public let logprob: Double
    public let probability: Double
    /// Raw top-k only: first enabled stage that masked this token (nil = survived).
    public let eliminatedBy: String?
    /// Raw top-k only: probability under the final sampling distribution.
    public let finalProbability: Double?
    public let finalLogit: Double?

    public var id: Int { tokenId }

    public init(
        tokenId: Int,
        text: String,
        logit: Double,
        logprob: Double,
        probability: Double,
        eliminatedBy: String? = nil,
        finalProbability: Double? = nil,
        finalLogit: Double? = nil
    ) {
        self.tokenId = tokenId
        self.text = text
        self.logit = logit
        self.logprob = logprob
        self.probability = probability
        self.eliminatedBy = eliminatedBy
        self.finalProbability = finalProbability
        self.finalLogit = finalLogit
    }

    private enum CodingKeys: String, CodingKey {
        case tokenId = "token_id"
        case text, logit, logprob, probability
        case eliminatedBy = "eliminated_by"
        case finalProbability = "final_probability"
        case finalLogit = "final_logit"
    }
}

/// Distribution after one stage (the first entry is always `raw_logits`).
public struct LabDecoderStageTrace: Codable, Equatable, Identifiable, Sendable {
    public let name: String
    public let maskedCount: Int
    public let newlyMasked: Int
    public let allowedCount: Int
    public let entropyNats: Double
    public let entropyBits: Double
    public let top: [LabDecoderCandidate]
    public let chosenProbability: Double?
    public let chosenRank: Int?
    public let grammarAllowedCount: Int?
    public let grammarMaskedCount: Int?

    public var id: String { name }

    public init(
        name: String,
        maskedCount: Int,
        newlyMasked: Int,
        allowedCount: Int,
        entropyNats: Double,
        entropyBits: Double,
        top: [LabDecoderCandidate],
        chosenProbability: Double? = nil,
        chosenRank: Int? = nil,
        grammarAllowedCount: Int? = nil,
        grammarMaskedCount: Int? = nil
    ) {
        self.name = name
        self.maskedCount = maskedCount
        self.newlyMasked = newlyMasked
        self.allowedCount = allowedCount
        self.entropyNats = entropyNats
        self.entropyBits = entropyBits
        self.top = top
        self.chosenProbability = chosenProbability
        self.chosenRank = chosenRank
        self.grammarAllowedCount = grammarAllowedCount
        self.grammarMaskedCount = grammarMaskedCount
    }

    private enum CodingKeys: String, CodingKey {
        case name
        case maskedCount = "masked_count"
        case newlyMasked = "newly_masked"
        case allowedCount = "allowed_count"
        case entropyNats = "entropy_nats"
        case entropyBits = "entropy_bits"
        case top
        case chosenProbability = "chosen_probability"
        case chosenRank = "chosen_rank"
        case grammarAllowedCount = "grammar_allowed_count"
        case grammarMaskedCount = "grammar_masked_count"
    }
}

/// One generated token with raw and post-processor measurements.
public struct LabDecoderStep: Codable, Equatable, Identifiable, Sendable {
    public let index: Int
    public let position: Int
    public let tokenId: Int?
    public let tokenText: String?
    public let isEos: Bool
    public let logprob: Double?
    public let probability: Double?
    public let rawLogprob: Double?
    public let rawProbability: Double?
    public let rawRank: Int?
    public let rawEntropyNats: Double?
    public let rawEntropyBits: Double?
    public let finalEntropyNats: Double?
    public let finalEntropyBits: Double?
    public let finalAllowedCount: Int?
    public let finalMaskedCount: Int?
    public let grammarAllowedCount: Int?
    public let grammarMaskedCount: Int?
    public let rawTop: [LabDecoderCandidate]
    public let stages: [LabDecoderStageTrace]
    public let failureReason: String?

    public var id: Int { index }

    public init(
        index: Int,
        position: Int,
        tokenId: Int?,
        tokenText: String?,
        isEos: Bool = false,
        logprob: Double? = nil,
        probability: Double? = nil,
        rawLogprob: Double? = nil,
        rawProbability: Double? = nil,
        rawRank: Int? = nil,
        rawEntropyNats: Double? = nil,
        rawEntropyBits: Double? = nil,
        finalEntropyNats: Double? = nil,
        finalEntropyBits: Double? = nil,
        finalAllowedCount: Int? = nil,
        finalMaskedCount: Int? = nil,
        grammarAllowedCount: Int? = nil,
        grammarMaskedCount: Int? = nil,
        rawTop: [LabDecoderCandidate] = [],
        stages: [LabDecoderStageTrace] = [],
        failureReason: String? = nil
    ) {
        self.index = index
        self.position = position
        self.tokenId = tokenId
        self.tokenText = tokenText
        self.isEos = isEos
        self.logprob = logprob
        self.probability = probability
        self.rawLogprob = rawLogprob
        self.rawProbability = rawProbability
        self.rawRank = rawRank
        self.rawEntropyNats = rawEntropyNats
        self.rawEntropyBits = rawEntropyBits
        self.finalEntropyNats = finalEntropyNats
        self.finalEntropyBits = finalEntropyBits
        self.finalAllowedCount = finalAllowedCount
        self.finalMaskedCount = finalMaskedCount
        self.grammarAllowedCount = grammarAllowedCount
        self.grammarMaskedCount = grammarMaskedCount
        self.rawTop = rawTop
        self.stages = stages
        self.failureReason = failureReason
    }

    private enum CodingKeys: String, CodingKey {
        case index, position
        case tokenId = "token_id"
        case tokenText = "token_text"
        case isEos = "is_eos"
        case logprob, probability
        case rawLogprob = "raw_logprob"
        case rawProbability = "raw_probability"
        case rawRank = "raw_rank"
        case rawEntropyNats = "raw_entropy_nats"
        case rawEntropyBits = "raw_entropy_bits"
        case finalEntropyNats = "final_entropy_nats"
        case finalEntropyBits = "final_entropy_bits"
        case finalAllowedCount = "final_allowed_count"
        case finalMaskedCount = "final_masked_count"
        case grammarAllowedCount = "grammar_allowed_count"
        case grammarMaskedCount = "grammar_masked_count"
        case rawTop = "raw_top"
        case stages
        case failureReason = "failure_reason"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = try c.decode(Int.self, forKey: .index)
        position = try c.decodeIfPresent(Int.self, forKey: .position) ?? index
        tokenId = try c.decodeIfPresent(Int.self, forKey: .tokenId)
        tokenText = try c.decodeIfPresent(String.self, forKey: .tokenText)
        isEos = try c.decodeIfPresent(Bool.self, forKey: .isEos) ?? false
        logprob = try c.decodeIfPresent(Double.self, forKey: .logprob)
        probability = try c.decodeIfPresent(Double.self, forKey: .probability)
        rawLogprob = try c.decodeIfPresent(Double.self, forKey: .rawLogprob)
        rawProbability = try c.decodeIfPresent(Double.self, forKey: .rawProbability)
        rawRank = try c.decodeIfPresent(Int.self, forKey: .rawRank)
        rawEntropyNats = try c.decodeIfPresent(Double.self, forKey: .rawEntropyNats)
        rawEntropyBits = try c.decodeIfPresent(Double.self, forKey: .rawEntropyBits)
        finalEntropyNats = try c.decodeIfPresent(Double.self, forKey: .finalEntropyNats)
        finalEntropyBits = try c.decodeIfPresent(Double.self, forKey: .finalEntropyBits)
        finalAllowedCount = try c.decodeIfPresent(Int.self, forKey: .finalAllowedCount)
        finalMaskedCount = try c.decodeIfPresent(Int.self, forKey: .finalMaskedCount)
        grammarAllowedCount = try c.decodeIfPresent(Int.self, forKey: .grammarAllowedCount)
        grammarMaskedCount = try c.decodeIfPresent(Int.self, forKey: .grammarMaskedCount)
        rawTop = try c.decodeIfPresent([LabDecoderCandidate].self, forKey: .rawTop) ?? []
        stages = try c.decodeIfPresent([LabDecoderStageTrace].self, forKey: .stages) ?? []
        failureReason = try c.decodeIfPresent(String.self, forKey: .failureReason)
    }

    /// The stage record for `name` (e.g. "grammar"), when that stage ran.
    public func stage(named name: String) -> LabDecoderStageTrace? {
        stages.first { $0.name == name }
    }
}

/// One live backend capability flag reported by the decoder probe.
public struct LabDecoderCapabilityFlag: Codable, Equatable, Sendable {
    public let supported: Bool
    public let demonstrated: Bool
    public let detail: String?
    public let reason: String?

    public init(supported: Bool, demonstrated: Bool = false, detail: String? = nil, reason: String? = nil) {
        self.supported = supported
        self.demonstrated = demonstrated
        self.detail = detail
        self.reason = reason
    }

    private enum CodingKeys: String, CodingKey {
        case supported, demonstrated, detail, reason
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        supported = try c.decodeIfPresent(Bool.self, forKey: .supported) ?? false
        demonstrated = try c.decodeIfPresent(Bool.self, forKey: .demonstrated) ?? false
        detail = try c.decodeIfPresent(String.self, forKey: .detail)
        reason = try c.decodeIfPresent(String.self, forKey: .reason)
    }
}

/// Live backend probe flags that keep the Protocol Gates panel honest.
public struct LabDecoderProbe: Codable, Equatable, Sendable {
    public let backend: String
    public let rawLogits: LabDecoderCapabilityFlag
    public let constrainedLogits: LabDecoderCapabilityFlag
    public let tokenLogprobs: LabDecoderCapabilityFlag
    public let kvCacheEdit: LabDecoderCapabilityFlag
    public let speculativeDraftVerify: LabDecoderCapabilityFlag
    public let kvCacheTrimmable: Bool?
    public let cacheClasses: [String]

    public init(
        backend: String,
        rawLogits: LabDecoderCapabilityFlag,
        constrainedLogits: LabDecoderCapabilityFlag,
        tokenLogprobs: LabDecoderCapabilityFlag,
        kvCacheEdit: LabDecoderCapabilityFlag,
        speculativeDraftVerify: LabDecoderCapabilityFlag,
        kvCacheTrimmable: Bool? = nil,
        cacheClasses: [String] = []
    ) {
        self.backend = backend
        self.rawLogits = rawLogits
        self.constrainedLogits = constrainedLogits
        self.tokenLogprobs = tokenLogprobs
        self.kvCacheEdit = kvCacheEdit
        self.speculativeDraftVerify = speculativeDraftVerify
        self.kvCacheTrimmable = kvCacheTrimmable
        self.cacheClasses = cacheClasses
    }

    private enum CodingKeys: String, CodingKey {
        case backend
        case rawLogits = "raw_logits"
        case constrainedLogits = "constrained_logits"
        case tokenLogprobs = "token_logprobs"
        case kvCacheEdit = "kv_cache_edit"
        case speculativeDraftVerify = "speculative_draft_verify"
        case kvCacheTrimmable = "kv_cache_trimmable"
        case cacheClasses = "cache_classes"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        backend = try c.decodeIfPresent(String.self, forKey: .backend) ?? "unknown"
        let missing = LabDecoderCapabilityFlag(supported: false, reason: "not reported by backend")
        rawLogits = try c.decodeIfPresent(LabDecoderCapabilityFlag.self, forKey: .rawLogits) ?? missing
        constrainedLogits = try c.decodeIfPresent(LabDecoderCapabilityFlag.self, forKey: .constrainedLogits) ?? missing
        tokenLogprobs = try c.decodeIfPresent(LabDecoderCapabilityFlag.self, forKey: .tokenLogprobs) ?? missing
        kvCacheEdit = try c.decodeIfPresent(LabDecoderCapabilityFlag.self, forKey: .kvCacheEdit) ?? missing
        speculativeDraftVerify = try c.decodeIfPresent(
            LabDecoderCapabilityFlag.self, forKey: .speculativeDraftVerify
        ) ?? missing
        kvCacheTrimmable = try c.decodeIfPresent(Bool.self, forKey: .kvCacheTrimmable)
        cacheClasses = try c.decodeIfPresent([String].self, forKey: .cacheClasses) ?? []
    }
}

/// Final runtime validation of a grammar-constrained output.
public struct LabDecoderGrammarResult: Codable, Equatable, Sendable {
    public let dialect: String
    public let schemaSha256: String
    public let grammarComplete: Bool
    public let jsonParseOk: Bool
    public let valid: Bool
    public let errors: [String]
    public let maskedCounts: [Int?]

    public init(
        dialect: String = "",
        schemaSha256: String = "",
        grammarComplete: Bool,
        jsonParseOk: Bool,
        valid: Bool,
        errors: [String] = [],
        maskedCounts: [Int?] = []
    ) {
        self.dialect = dialect
        self.schemaSha256 = schemaSha256
        self.grammarComplete = grammarComplete
        self.jsonParseOk = jsonParseOk
        self.valid = valid
        self.errors = errors
        self.maskedCounts = maskedCounts
    }

    private enum CodingKeys: String, CodingKey {
        case dialect
        case schemaSha256 = "schema_sha256"
        case grammarComplete = "grammar_complete"
        case jsonParseOk = "json_parse_ok"
        case valid, errors
        case maskedCounts = "masked_counts"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        dialect = try c.decodeIfPresent(String.self, forKey: .dialect) ?? ""
        schemaSha256 = try c.decodeIfPresent(String.self, forKey: .schemaSha256) ?? ""
        grammarComplete = try c.decodeIfPresent(Bool.self, forKey: .grammarComplete) ?? false
        jsonParseOk = try c.decodeIfPresent(Bool.self, forKey: .jsonParseOk) ?? false
        valid = try c.decodeIfPresent(Bool.self, forKey: .valid) ?? false
        errors = try c.decodeIfPresent([String].self, forKey: .errors) ?? []
        maskedCounts = try c.decodeIfPresent([Int?].self, forKey: .maskedCounts) ?? []
    }
}

/// Echo of one configured processor with its effective parameters.
public struct LabDecoderProcessorEcho: Codable, Equatable, Sendable {
    public let name: String
    public let enabled: Bool
    public let params: [String: JSONValue]

    public init(name: String, enabled: Bool, params: [String: JSONValue] = [:]) {
        self.name = name
        self.enabled = enabled
        self.params = params
    }
}

/// Wall-clock timing of one trace.
public struct LabDecoderTiming: Codable, Equatable, Sendable {
    public let totalMs: Double?
    public let ttftMs: Double?
    public let decodeTokensPerS: Double?

    public init(totalMs: Double? = nil, ttftMs: Double? = nil, decodeTokensPerS: Double? = nil) {
        self.totalMs = totalMs
        self.ttftMs = ttftMs
        self.decodeTokensPerS = decodeTokensPerS
    }

    private enum CodingKeys: String, CodingKey {
        case totalMs = "total_ms"
        case ttftMs = "ttft_ms"
        case decodeTokensPerS = "decode_tokens_per_s"
    }
}

/// `POST /v1/labs/decoder/trace` response.
public struct LabDecoderTraceResponse: Codable, Equatable, Sendable {
    public let apiVersion: String
    public let provenance: String
    public let backend: String
    public let evidence: String
    public let modelId: String
    public let adapterPath: String?
    public let adapterScale: Double?
    public let seed: Int
    public let sampler: String
    public let maxNewTokens: Int
    public let processors: [LabDecoderProcessorEcho]
    public let stageOrder: [String]
    public let vocabSize: Int
    public let eosTokenIds: [Int]
    public let promptTokenCount: Int
    public let chatTemplateApplied: Bool
    public let generatedTokenIds: [Int]
    public let generatedText: String
    public let finishReason: String
    public let failureReason: String?
    public let steps: [LabDecoderStep]
    public let grammar: LabDecoderGrammarResult?
    public let timing: LabDecoderTiming
    public let probe: LabDecoderProbe?
    public let marginDisclaimer: String

    public init(
        apiVersion: String = "p3.1.mlx-decoder-trace.v1",
        provenance: String,
        backend: String,
        evidence: String,
        modelId: String,
        adapterPath: String? = nil,
        adapterScale: Double? = nil,
        seed: Int,
        sampler: String = "gumbel_max.pcg64.v1",
        maxNewTokens: Int,
        processors: [LabDecoderProcessorEcho] = [],
        stageOrder: [String] = [],
        vocabSize: Int = 0,
        eosTokenIds: [Int] = [],
        promptTokenCount: Int = 0,
        chatTemplateApplied: Bool = false,
        generatedTokenIds: [Int] = [],
        generatedText: String = "",
        finishReason: String = "eos",
        failureReason: String? = nil,
        steps: [LabDecoderStep] = [],
        grammar: LabDecoderGrammarResult? = nil,
        timing: LabDecoderTiming = LabDecoderTiming(),
        probe: LabDecoderProbe? = nil,
        marginDisclaimer: String = ""
    ) {
        self.apiVersion = apiVersion
        self.provenance = provenance
        self.backend = backend
        self.evidence = evidence
        self.modelId = modelId
        self.adapterPath = adapterPath
        self.adapterScale = adapterScale
        self.seed = seed
        self.sampler = sampler
        self.maxNewTokens = maxNewTokens
        self.processors = processors
        self.stageOrder = stageOrder
        self.vocabSize = vocabSize
        self.eosTokenIds = eosTokenIds
        self.promptTokenCount = promptTokenCount
        self.chatTemplateApplied = chatTemplateApplied
        self.generatedTokenIds = generatedTokenIds
        self.generatedText = generatedText
        self.finishReason = finishReason
        self.failureReason = failureReason
        self.steps = steps
        self.grammar = grammar
        self.timing = timing
        self.probe = probe
        self.marginDisclaimer = marginDisclaimer
    }

    private enum CodingKeys: String, CodingKey {
        case apiVersion = "api_version"
        case provenance, backend, evidence
        case modelId = "model_id"
        case adapterPath = "adapter_path"
        case adapterScale = "adapter_scale"
        case seed, sampler
        case maxNewTokens = "max_new_tokens"
        case processors
        case stageOrder = "stage_order"
        case vocabSize = "vocab_size"
        case eosTokenIds = "eos_token_ids"
        case promptTokenCount = "prompt_token_count"
        case chatTemplateApplied = "chat_template_applied"
        case generatedTokenIds = "generated_token_ids"
        case generatedText = "generated_text"
        case finishReason = "finish_reason"
        case failureReason = "failure_reason"
        case steps, grammar, timing, probe
        case marginDisclaimer = "margin_disclaimer"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        apiVersion = try c.decodeIfPresent(String.self, forKey: .apiVersion) ?? ""
        provenance = try c.decodeIfPresent(String.self, forKey: .provenance) ?? LabProvenanceKind.sampleFixture.rawValue
        backend = try c.decodeIfPresent(String.self, forKey: .backend) ?? "unknown"
        evidence = try c.decodeIfPresent(String.self, forKey: .evidence) ?? "unverified"
        modelId = try c.decodeIfPresent(String.self, forKey: .modelId) ?? ""
        adapterPath = try c.decodeIfPresent(String.self, forKey: .adapterPath)
        adapterScale = try c.decodeIfPresent(Double.self, forKey: .adapterScale)
        seed = try c.decodeIfPresent(Int.self, forKey: .seed) ?? 0
        sampler = try c.decodeIfPresent(String.self, forKey: .sampler) ?? ""
        maxNewTokens = try c.decodeIfPresent(Int.self, forKey: .maxNewTokens) ?? 0
        processors = try c.decodeIfPresent([LabDecoderProcessorEcho].self, forKey: .processors) ?? []
        stageOrder = try c.decodeIfPresent([String].self, forKey: .stageOrder) ?? []
        vocabSize = try c.decodeIfPresent(Int.self, forKey: .vocabSize) ?? 0
        eosTokenIds = try c.decodeIfPresent([Int].self, forKey: .eosTokenIds) ?? []
        promptTokenCount = try c.decodeIfPresent(Int.self, forKey: .promptTokenCount) ?? 0
        chatTemplateApplied = try c.decodeIfPresent(Bool.self, forKey: .chatTemplateApplied) ?? false
        generatedTokenIds = try c.decodeIfPresent([Int].self, forKey: .generatedTokenIds) ?? []
        generatedText = try c.decodeIfPresent(String.self, forKey: .generatedText) ?? ""
        finishReason = try c.decodeIfPresent(String.self, forKey: .finishReason) ?? "unknown"
        failureReason = try c.decodeIfPresent(String.self, forKey: .failureReason)
        steps = try c.decodeIfPresent([LabDecoderStep].self, forKey: .steps) ?? []
        grammar = try c.decodeIfPresent(LabDecoderGrammarResult.self, forKey: .grammar)
        timing = try c.decodeIfPresent(LabDecoderTiming.self, forKey: .timing) ?? LabDecoderTiming()
        probe = try c.decodeIfPresent(LabDecoderProbe.self, forKey: .probe)
        marginDisclaimer = try c.decodeIfPresent(String.self, forKey: .marginDisclaimer) ?? ""
    }

    /// Honest provenance badge ("Live MLX" only when the real MLX backend ran).
    public var provenanceKind: LabProvenanceKind {
        LabProvenanceKind(rawValue: provenance) ?? .sampleFixture
    }

    /// Emitted token steps (failed steps carry no token).
    public var tokenSteps: [LabDecoderStep] {
        steps.filter { $0.tokenId != nil }
    }
}

// MARK: - Same-seed diff

/// Exact apples-to-apples comparison of two traces that share prompt and seed.
public struct LabDecoderTraceDiff: Equatable, Sendable {
    public let sameSeed: Bool
    public let sameModel: Bool
    /// Index of the first step whose chosen token differs (nil = identical tokens).
    public let firstDivergence: Int?
    public let changedStepCount: Int
    public let previousTokenCount: Int
    public let currentTokenCount: Int
    /// Processor names whose enabled flag or parameters changed between runs.
    public let changedProcessors: [String]

    public var identical: Bool { firstDivergence == nil }

    public static func compare(
        previous: LabDecoderTraceResponse,
        current: LabDecoderTraceResponse
    ) -> LabDecoderTraceDiff {
        let old = previous.tokenSteps.compactMap(\.tokenId)
        let new = current.tokenSteps.compactMap(\.tokenId)
        var first: Int?
        var changed = 0
        for index in 0..<max(old.count, new.count) {
            let a = index < old.count ? old[index] : nil
            let b = index < new.count ? new[index] : nil
            if a != b {
                changed += 1
                if first == nil { first = index }
            }
        }
        var names: [String] = []
        let oldByName = Dictionary(previous.processors.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        let newByName = Dictionary(current.processors.map { ($0.name, $0) }, uniquingKeysWith: { a, _ in a })
        for name in Set(oldByName.keys).union(newByName.keys).sorted() where oldByName[name] != newByName[name] {
            names.append(name)
        }
        if previous.processors.map(\.name) != current.processors.map(\.name), !names.contains("order") {
            names.append("order")
        }
        return LabDecoderTraceDiff(
            sameSeed: previous.seed == current.seed,
            sameModel: previous.modelId == current.modelId,
            firstDivergence: first,
            changedStepCount: changed,
            previousTokenCount: old.count,
            currentTokenCount: new.count,
            changedProcessors: names
        )
    }
}
