// Pip v2 · P3·1 Live Decoder Lab store.
//
// Drives `POST /v1/labs/decoder/trace`: an ordered, toggleable, reorderable
// processor pipeline (temperature / top-k / top-p / min-p / typical-p /
// repetition + frequency penalty / logit bias / JSON grammar), a fixed seed for
// apples-to-apples diffs, and the latest + previous traces. Lives outside
// `L4Workbenches/LLMWorkbench/Decoder/` so the M7·3 SwiftUI-only parity checks on
// the decoder views stay satisfied. Without a transport it reports the offline
// sample fixture — never "Live MLX".

import Combine
import Foundation
import PipSchema

@MainActor
public final class PipDecoderLabStore: ObservableObject {
    public static let defaultPrompt =
        "Describe Paris as a JSON object with keys city, country and is_capital."
    public static let defaultSchemaText = """
    {
      "type": "object",
      "additionalProperties": false,
      "required": ["city", "country", "is_capital"],
      "properties": {
        "city": {"type": "string"},
        "country": {"type": "string"},
        "is_capital": {"type": "boolean"}
      }
    }
    """

    @Published public var prompt: String = PipDecoderLabStore.defaultPrompt
    @Published public var systemPrompt: String = ""
    @Published public var modelId: String = ""
    @Published public var seed: Int = 7
    @Published public var maxNewTokens: Int = 48
    @Published public var useChatTemplate: Bool = true
    @Published public var processors: [LabDecoderProcessorSpec] = LabDecoderProcessorSpec.defaultPipeline()
    @Published public var grammarSchemaText: String = PipDecoderLabStore.defaultSchemaText
    @Published public var selectedStepIndex: Int?
    @Published public private(set) var trace: LabDecoderTraceResponse?
    @Published public private(set) var previousTrace: LabDecoderTraceResponse?
    @Published public private(set) var isRunning: Bool = false
    @Published public private(set) var isConnected: Bool = false
    @Published public private(set) var errorMessage: String?
    @Published public private(set) var statusMessage: String?

    private var transport: PipLabsTransport?

    public init(transport: PipLabsTransport? = nil) {
        self.transport = transport
        self.isConnected = transport != nil
    }

    // MARK: Provenance

    /// Provenance of what is on screen: the latest trace, else the sample fixture.
    public var provenance: LabProvenanceKind {
        trace?.provenanceKind ?? .sampleFixture
    }

    public var provenanceLabel: String { provenance.label }

    public var isLiveMLX: Bool { provenance == .liveMLX }

    /// The latest live backend probe (nil until a trace has run).
    public var probe: LabDecoderProbe? { trace?.probe }

    public var selectedStep: LabDecoderStep? {
        guard let trace, let selectedStepIndex else { return nil }
        return trace.steps.first { $0.index == selectedStepIndex }
    }

    /// Same-seed diff between the previous and latest trace, when comparable.
    public var diff: LabDecoderTraceDiff? {
        guard let previousTrace, let trace else { return nil }
        return LabDecoderTraceDiff.compare(previous: previousTrace, current: trace)
    }

    // MARK: Transport

    public func attachTransport(_ transport: PipLabsTransport?) {
        self.transport = transport
        isConnected = transport != nil
        if transport == nil {
            trace = nil
            previousTrace = nil
            selectedStepIndex = nil
        }
    }

    // MARK: Pipeline editing

    public func spec(_ name: LabDecoderProcessorName) -> LabDecoderProcessorSpec? {
        processors.first { $0.name == name }
    }

    public func isEnabled(_ name: LabDecoderProcessorName) -> Bool {
        spec(name)?.enabled ?? false
    }

    public func setEnabled(_ name: LabDecoderProcessorName, _ enabled: Bool) {
        update(name) { $0.enabled = enabled }
    }

    public func toggle(_ name: LabDecoderProcessorName) {
        update(name) { $0.enabled.toggle() }
    }

    /// Move a stage one slot earlier (`up`) or later in the ordered pipeline.
    public func move(_ name: LabDecoderProcessorName, up: Bool) {
        guard let index = processors.firstIndex(where: { $0.name == name }) else { return }
        let target = up ? index - 1 : index + 1
        guard processors.indices.contains(target) else { return }
        processors.swapAt(index, target)
    }

    public func setValue(_ name: LabDecoderProcessorName, value: Double) {
        update(name) { spec in
            switch name {
            case .temperature: spec.value = min(10.0, max(0.0, value))
            case .topP, .typicalP: spec.p = min(1.0, max(0.01, value))
            case .minP: spec.p = min(1.0, max(0.0, value))
            case .repetitionPenalty: spec.penalty = min(10.0, max(1.0, value))
            case .frequencyPenalty: spec.penalty = min(2.0, max(-2.0, value))
            case .topK: spec.k = max(1, Int(value.rounded()))
            case .logitBias, .grammar: break
            }
        }
    }

    public func setContextSize(_ name: LabDecoderProcessorName, _ size: Int) {
        guard name == .repetitionPenalty || name == .frequencyPenalty else { return }
        update(name) { $0.contextSize = min(8192, max(1, size)) }
    }

    /// Current logit-bias map (token id → additive bias).
    public var biases: [Int: Double] {
        var out: [Int: Double] = [:]
        for (key, value) in spec(.logitBias)?.biases ?? [:] {
            if let id = Int(key) { out[id] = value }
        }
        return out
    }

    /// Set (and enable) a logit bias; `-100` effectively bans the token.
    public func setBias(tokenId: Int, bias: Double) {
        guard tokenId >= 0 else { return }
        let clamped = min(1000.0, max(-1000.0, bias))
        if spec(.logitBias) == nil {
            processors.insert(LabDecoderProcessorSpec(name: .logitBias, biases: [:]), at: 0)
        }
        update(.logitBias) { spec in
            var map = spec.biases ?? [:]
            map[String(tokenId)] = clamped
            spec.biases = map
            spec.enabled = true
        }
    }

    public func removeBias(tokenId: Int) {
        update(.logitBias) { spec in
            var map = spec.biases ?? [:]
            map.removeValue(forKey: String(tokenId))
            spec.biases = map
        }
    }

    public func clearBiases() {
        update(.logitBias) { $0.biases = [:] }
    }

    public func resetPipeline() {
        processors = LabDecoderProcessorSpec.defaultPipeline()
        grammarSchemaText = Self.defaultSchemaText
    }

    private func update(_ name: LabDecoderProcessorName, _ mutate: (inout LabDecoderProcessorSpec) -> Void) {
        guard let index = processors.firstIndex(where: { $0.name == name }) else { return }
        var copy = processors[index]
        mutate(&copy)
        processors[index] = copy
    }

    // MARK: Request

    public enum BuildError: Error, Equatable, CustomStringConvertible {
        case emptyPrompt
        case invalidSchema(String)

        public var description: String {
            switch self {
            case .emptyPrompt: return "Enter a prompt before running a decoder trace."
            case .invalidSchema(let reason): return "JSON schema is not valid JSON: \(reason)"
            }
        }
    }

    /// Build the trace request from the current controls (grammar schema parsed here).
    public func buildRequest() throws -> LabDecoderTraceRequest {
        let trimmed = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { throw BuildError.emptyPrompt }
        var specs = processors
        if let index = specs.firstIndex(where: { $0.name == .grammar }) {
            if specs[index].enabled {
                specs[index].jsonSchema = try Self.parseSchema(grammarSchemaText)
            } else {
                specs[index].jsonSchema = nil
            }
        }
        let model = modelId.trimmingCharacters(in: .whitespacesAndNewlines)
        let system = systemPrompt.trimmingCharacters(in: .whitespacesAndNewlines)
        return LabDecoderTraceRequest(
            modelId: model.isEmpty ? nil : model,
            prompt: prompt,
            systemPrompt: system.isEmpty ? nil : system,
            useChatTemplate: useChatTemplate,
            enableThinking: false,
            seed: max(0, seed),
            maxNewTokens: min(256, max(1, maxNewTokens)),
            topKTrace: 5,
            processors: specs
        )
    }

    public static func parseSchema(_ text: String) throws -> JSONValue {
        guard let data = text.data(using: .utf8) else {
            throw BuildError.invalidSchema("not UTF-8")
        }
        do {
            let value = try LabDecoderJSON.decoder().decode(JSONValue.self, from: data)
            guard case .object = value else {
                throw BuildError.invalidSchema("the schema must be a JSON object")
            }
            return value
        } catch let error as BuildError {
            throw error
        } catch {
            throw BuildError.invalidSchema(String(describing: error))
        }
    }

    // MARK: Run

    public func run() async {
        guard let transport else {
            errorMessage = "Connect the Pip engine (Local MLX) to run a live decoder trace."
            return
        }
        let request: LabDecoderTraceRequest
        do {
            request = try buildRequest()
        } catch {
            errorMessage = String(describing: error)
            return
        }
        isRunning = true
        errorMessage = nil
        statusMessage = nil
        defer { isRunning = false }
        do {
            let response = try await transport.traceDecoder(request)
            previousTrace = trace
            trace = response
            selectedStepIndex = response.tokenSteps.first?.index
            statusMessage = Self.summary(response)
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func dismissMessages() {
        errorMessage = nil
        statusMessage = nil
    }

    static func summary(_ response: LabDecoderTraceResponse) -> String {
        var parts = [
            "\(response.provenanceKind.label) · \(response.modelId)",
            "\(response.tokenSteps.count) tokens · seed \(response.seed)",
            "finish: \(response.finishReason)",
        ]
        if let grammar = response.grammar {
            parts.append(grammar.valid ? "grammar output valid" : "grammar output INVALID")
        }
        return parts.joined(separator: " · ")
    }

    private static func describe(_ error: Error) -> String {
        if let api = error as? PipChatAPIError {
            return api.description
        }
        return String(describing: error)
    }
}
