// Pip v2 · P3·2 Live white-box Internals store.
//
// Drives the four `/v1/labs/internals/*` probes (tokenizer & embeddings, logit
// lens, activation steering, gradient saliency) for the LLM → Internals lab and
// the chat "Inspect in Internals" action. Lives outside
// `L4Workbenches/LLMWorkbench/Internals/` so the M7·1 SwiftUI-only parity checks
// on those views stay satisfied (Foundation/Combine/PipSchema stay here).
//
// Honesty rules: without a transport nothing claims to be live (views fall back
// to their labelled sample fixtures); when the active chat provider is a
// black-box HTTP endpoint (Ollama, LM Studio, remote) probes are refused until
// the user explicitly picks a local MLX checkpoint ("Run Probe on Local MLX"),
// and every result keeps the provenance/evidence labels the daemon returned.

import Combine
import Foundation
import PipSchema
import SwiftUI

// MARK: - SwiftUI environment seams

private struct PipInternalsStoreKey: EnvironmentKey {
    static let defaultValue: PipInternalsStore? = nil
}

private struct PipInternalsInspectSequenceKey: EnvironmentKey {
    static let defaultValue: Int = 0
}

public extension EnvironmentValues {
    /// Shared Internals store owned by `PipChatStore` (nil in the separate L4
    /// window and previews, where `InternalsLabView` builds its own store).
    var pipInternalsStore: PipInternalsStore? {
        get { self[PipInternalsStoreKey.self] }
        set { self[PipInternalsStoreKey.self] = newValue }
    }

    /// Increments every time a chat turn asks to be inspected, so the LLM
    /// workbench can switch to its Internals section.
    var pipInternalsInspectSequence: Int {
        get { self[PipInternalsInspectSequenceKey.self] }
        set { self[PipInternalsInspectSequenceKey.self] = newValue }
    }
}

// MARK: - Store

@MainActor
public final class PipInternalsStore: ObservableObject {
    public static let defaultPrompt = "What is the capital of France?"
    public static let defaultPositivePrompts = "I love this. It is wonderful, joyful and brilliant."
    public static let defaultNegativePrompts = "I hate this. It is terrible, miserable and awful."
    public static let maxSteerLayers = 8

    // Prompt shared by all four probes
    @Published public var prompt: String = PipInternalsStore.defaultPrompt
    @Published public var systemPrompt: String = ""
    @Published public var useChatTemplate: Bool = true
    /// Explicit local MLX checkpoint for the probes ("" = the active Local MLX chat model).
    @Published public var probeModelId: String = "" {
        didSet { usesInspectModel = false }
    }

    // Logit lens controls
    @Published public var lensTopK: Int = 5
    @Published public var lensAllPositions: Bool = false
    @Published public var lensLayerStride: Int = 1
    @Published public var lensTargetToken: String = ""

    // Steering controls
    /// Comma-separated block indices; empty = the middle block of the last probed model.
    @Published public var steerLayersText: String = ""
    @Published public var steerAlpha: Double = 2.0
    @Published public var steerPositiveText: String = PipInternalsStore.defaultPositivePrompts
    @Published public var steerNegativeText: String = PipInternalsStore.defaultNegativePrompts
    @Published public var steerNormalize: Bool = false
    @Published public var steerInjectLastOnly: Bool = false
    @Published public var steerMaxNewTokens: Int = 24
    /// Comma-separated target strings (leading spaces are kept: " great, terrible").
    @Published public var steerTargetTokensText: String = ""

    // Saliency controls
    @Published public var saliencyTargetToken: String = ""
    @Published public var saliencyFoilToken: String = ""
    @Published public var saliencyUseLogprob: Bool = false
    @Published public var saliencyMaxSeqLen: Int = 256

    // Results & status
    @Published public private(set) var tokenizeResult: LabInternalsTokenizeResponse?
    @Published public private(set) var lensResult: LabInternalsLogitLensResponse?
    @Published public private(set) var steerResult: LabInternalsSteerResponse?
    @Published public private(set) var saliencyResult: LabInternalsSaliencyResponse?
    @Published private var runningRequests: [LabInternalsOperation: UUID] = [:]
    public var running: Set<LabInternalsOperation> { Set(runningRequests.keys) }
    @Published public private(set) var errors: [LabInternalsOperation: String] = [:]
    @Published public private(set) var statusMessage: String?
    @Published public private(set) var capabilities: LabCapabilities?
    @Published public private(set) var isConnected: Bool = false
    /// Incremented by every "Inspect in Internals" hand-off.
    @Published public private(set) var inspectSequence: Int = 0
    @Published public private(set) var lastInspect: PipInternalsInspectRequest?
    /// The Internals panel a hand-off wants in front (consumed by `InternalsLabView`).
    @Published public var requestedPanel: LabInternalsOperation?

    private var transport: PipLabsTransport?
    private var preferredModelProvider: (@MainActor () -> String?)?
    private var probeGeneration = 0
    private var usesInspectModel = false

    public init(transport: PipLabsTransport? = nil, capabilities: LabCapabilities? = nil) {
        self.transport = transport
        self.isConnected = transport != nil
        self.capabilities = capabilities
    }

    // MARK: Wiring

    public func attachTransport(_ transport: PipLabsTransport?) {
        if let transport, let current = self.transport, current === transport {
            return
        }
        self.transport = transport
        isConnected = transport != nil
        clearResults()
        if transport == nil {
            capabilities = nil
        }
    }

    public func updateCapabilities(_ capabilities: LabCapabilities?) {
        self.capabilities = capabilities
    }

    /// Fetch `/v1/labs/capabilities` (provider kind, local MLX checkpoints) when
    /// this store is not fed by `PipChatStore` (the separate L4 window).
    public func refreshCapabilities() async {
        guard let transport else { return }
        if let caps = try? await transport.fetchCapabilities() {
            capabilities = caps
        }
    }

    /// Source of the user's configured MLX learning model (the Training Lab base model).
    public func setPreferredModelProvider(_ provider: (@MainActor () -> String?)?) {
        preferredModelProvider = provider
    }

    public func clearResults() {
        probeGeneration += 1
        runningRequests.removeAll()
        tokenizeResult = nil
        lensResult = nil
        steerResult = nil
        saliencyResult = nil
        errors = [:]
        statusMessage = nil
    }

    public func dismissMessages() {
        errors = [:]
        statusMessage = nil
    }

    // MARK: Provider honesty

    /// True when the active chat provider is a black-box HTTP endpoint (no hidden states).
    public var activeProviderIsBlackBox: Bool {
        guard let capabilities else { return false }
        return capabilities.activeProvider != ChatProviderPreset.mlxLocal.rawValue
    }

    public var isOllamaActive: Bool {
        capabilities?.providerKind == "ollama"
            || capabilities?.activeProvider == ChatProviderPreset.localOllama.rawValue
    }

    /// Disclosure shown whenever a black-box provider is active.
    public var blackBoxDisclosure: String? {
        guard activeProviderIsBlackBox, let capabilities else { return nil }
        let name = isOllamaActive ? "Ollama" : capabilities.activeProvider
        let model = capabilities.activeModel.isEmpty ? "" : " (\(capabilities.activeModel))"
        return "\(name)\(model) is a black-box HTTP runtime: it exposes no hidden states, "
            + "per-layer logits or gradients, so these probes never inspect it. They run on a "
            + "local MLX checkpoint instead, and results describe only that checkpoint."
    }

    public var localMlxModelIds: [String] {
        capabilities?.localMlxModels.map(\.modelId) ?? []
    }

    /// The configured MLX learning model "Run Probe on Local MLX" will use.
    public var suggestedLocalModelId: String? {
        let override = Self.trimmed(probeModelId)
        if !override.isEmpty { return override }
        if let preferred = preferredModelProvider?().map(Self.trimmed), !preferred.isEmpty,
           localMlxModelIds.contains(preferred) {
            return preferred
        }
        if let loaded = capabilities?.loadedMlxModel, !loaded.isEmpty { return loaded }
        if !activeProviderIsBlackBox, let active = capabilities?.activeModel, !active.isEmpty {
            return active
        }
        return localMlxModelIds.first
    }

    /// Model id sent with every request (nil = the daemon's active Local MLX model).
    public var requestModelId: String? {
        let override = Self.trimmed(probeModelId)
        return override.isEmpty ? nil : override
    }

    /// A black-box provider is active and no local MLX checkpoint has been chosen yet.
    public var needsLocalMlxChoice: Bool {
        activeProviderIsBlackBox && requestModelId == nil
    }

    public var canRunProbes: Bool {
        transport != nil && !needsLocalMlxChoice
    }

    /// One-click switch to a local MLX checkpoint, then tokenize + logit lens.
    public func runProbeOnLocalMLX() async {
        guard let model = suggestedLocalModelId else {
            statusMessage = nil
            errors[.logitLens] = "No local MLX checkpoint was discovered. Download an MLX model "
                + "(e.g. into the Hugging Face cache) or pick one in Settings → Local MLX."
            return
        }
        probeModelId = model
        await runInspectProbes()
    }

    // MARK: Inspect in Internals

    /// Seed the lab from the stored user turn for a new, templated probe (no network).
    public func prepareInspect(_ request: PipInternalsInspectRequest) {
        clearResults()
        prompt = request.prompt
        systemPrompt = request.systemPrompt ?? ""
        useChatTemplate = true
        if let turnModel = request.modelId, localMlxModelIds.contains(turnModel) {
            probeModelId = turnModel
            usesInspectModel = true
        } else if usesInspectModel {
            probeModelId = ""
        }
        lastInspect = request
        requestedPanel = .logitLens
        inspectSequence += 1
        if needsLocalMlxChoice, let disclosure = blackBoxDisclosure {
            statusMessage = disclosure + " Use Run Probe on Local MLX to inspect this prompt."
        }
    }

    /// Pre-populate and run tokenize + logit lens on the turn's prompt.
    public func inspect(_ request: PipInternalsInspectRequest) async {
        prepareInspect(request)
        guard canRunProbes else { return }
        await runInspectProbes()
    }

    public func runInspectProbes() async {
        let generation = probeGeneration
        await run(.tokenize)
        guard !Task.isCancelled, generation == probeGeneration else { return }
        await run(.logitLens)
    }

    // MARK: Requests

    public enum BuildError: Error, Equatable, CustomStringConvertible {
        case emptyPrompt
        case invalidLayers(String)
        case missingLayers
        case missingContrastPrompts
        case invalidValue(String)

        public var description: String {
            switch self {
            case .emptyPrompt:
                return "Enter a prompt before running a white-box probe."
            case .invalidLayers(let detail):
                return "Steering layers must be comma-separated block indices: \(detail)"
            case .missingLayers:
                return "Enter at least one steering layer (block index), or run the logit lens first."
            case .missingContrastPrompts:
                return "Contrastive steering needs at least one positive and one negative prompt (one per line)."
            case .invalidValue(let detail):
                return detail
            }
        }
    }

    private func basePrompt() throws -> (String, String?) {
        guard !Self.trimmed(prompt).isEmpty else { throw BuildError.emptyPrompt }
        let system = Self.trimmed(systemPrompt)
        return (prompt, system.isEmpty ? nil : system)
    }

    public func buildTokenizeRequest() throws -> LabInternalsTokenizeRequest {
        let (text, system) = try basePrompt()
        return LabInternalsTokenizeRequest(
            modelId: requestModelId,
            prompt: text,
            systemPrompt: system,
            useChatTemplate: useChatTemplate
        )
    }

    public func buildLogitLensRequest() throws -> LabInternalsLogitLensRequest {
        let (text, system) = try basePrompt()
        let target = lensTargetToken.trimmingCharacters(in: .newlines)
        return LabInternalsLogitLensRequest(
            modelId: requestModelId,
            prompt: text,
            systemPrompt: system,
            useChatTemplate: useChatTemplate,
            topK: min(20, max(1, lensTopK)),
            layerStride: min(64, max(1, lensLayerStride)),
            positions: lensAllPositions ? "all" : "last",
            maxPositions: 32,
            includeEmbeddings: true,
            targetToken: target.trimmingCharacters(in: .whitespaces).isEmpty ? nil : target
        )
    }

    /// Number of blocks of the last probed model (for default steering layer).
    public var numLayersHint: Int? {
        let headers: [LabInternalsHeader?] = [
            lensResult?.header, steerResult?.header, tokenizeResult?.header, saliencyResult?.header,
        ]
        return headers.compactMap { $0?.architecture.numLayers }.first
    }

    public func buildSteerRequest() throws -> LabInternalsSteerRequest {
        let (text, system) = try basePrompt()
        var layers = try Self.parseLayers(steerLayersText)
        if layers.isEmpty {
            guard let count = numLayersHint, count > 0 else { throw BuildError.missingLayers }
            layers = [count / 2]
        }
        guard steerAlpha.isFinite, abs(steerAlpha) <= 256 else {
            throw BuildError.invalidValue("Steering alpha must be a finite number within ±256.")
        }
        let positives = Self.parseLines(steerPositiveText)
        let negatives = Self.parseLines(steerNegativeText)
        guard !positives.isEmpty, !negatives.isEmpty else { throw BuildError.missingContrastPrompts }
        return LabInternalsSteerRequest(
            modelId: requestModelId,
            prompt: text,
            systemPrompt: system,
            useChatTemplate: useChatTemplate,
            layers: layers,
            alpha: steerAlpha,
            vectorMode: "contrastive",
            positivePrompts: Array(positives.prefix(16)),
            negativePrompts: Array(negatives.prefix(16)),
            contrastPosition: "last",
            normalize: steerNormalize,
            injectPositions: steerInjectLastOnly ? "last" : "all",
            maxNewTokens: min(64, max(0, steerMaxNewTokens)),
            topK: 8,
            targetTokens: Array(Self.parseList(steerTargetTokensText).prefix(8))
        )
    }

    public func buildSaliencyRequest() throws -> LabInternalsSaliencyRequest {
        let (text, system) = try basePrompt()
        let target = saliencyTargetToken.trimmingCharacters(in: .newlines)
        let foil = saliencyFoilToken.trimmingCharacters(in: .newlines)
        return LabInternalsSaliencyRequest(
            modelId: requestModelId,
            prompt: text,
            systemPrompt: system,
            useChatTemplate: useChatTemplate,
            targetToken: target.trimmingCharacters(in: .whitespaces).isEmpty ? nil : target,
            foilToken: foil.trimmingCharacters(in: .whitespaces).isEmpty ? nil : foil,
            objective: saliencyUseLogprob ? "logprob" : "logit",
            maxSeqLen: min(512, max(1, saliencyMaxSeqLen)),
            topK: 5
        )
    }

    /// Parse "12" / "8, 12" / "8 12" into unique non-negative block indices (≤ 8).
    public static func parseLayers(_ text: String) throws -> [Int] {
        let parts = text
            .split(whereSeparator: { $0 == "," || $0 == " " || $0 == "\n" || $0 == "\t" })
            .map(String.init)
            .filter { !$0.isEmpty }
        var out: [Int] = []
        for part in parts {
            guard let value = Int(part), value >= 0 else { throw BuildError.invalidLayers(part) }
            if !out.contains(value) { out.append(value) }
        }
        if out.count > maxSteerLayers {
            throw BuildError.invalidLayers("at most \(maxSteerLayers) layers")
        }
        return out
    }

    /// Non-empty lines (contrast prompts are one per line).
    public static func parseLines(_ text: String) -> [String] {
        text.split(whereSeparator: \.isNewline)
            .map { String($0).trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
    }

    /// Comma-separated strings, keeping leading spaces (they matter to BPE tokenizers).
    public static func parseList(_ text: String) -> [String] {
        text.split(separator: ",", omittingEmptySubsequences: true)
            .map { piece -> String in
                var value = String(piece).replacingOccurrences(of: "\n", with: "")
                while let last = value.last, last == " " || last == "\t" { value.removeLast() }
                return value
            }
            .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
    }

    // MARK: Run

    public func isRunning(_ operation: LabInternalsOperation) -> Bool {
        runningRequests[operation] != nil
    }

    public func error(for operation: LabInternalsOperation) -> String? {
        errors[operation]
    }

    public func provenance(for operation: LabInternalsOperation) -> LabProvenanceKind {
        header(for: operation)?.provenanceKind ?? .sampleFixture
    }

    public func header(for operation: LabInternalsOperation) -> LabInternalsHeader? {
        switch operation {
        case .tokenize: return tokenizeResult?.header
        case .logitLens: return lensResult?.header
        case .steer: return steerResult?.header
        case .saliency: return saliencyResult?.header
        }
    }

    public func run(_ operation: LabInternalsOperation) async {
        guard !Task.isCancelled else { return }
        guard let transport else {
            errors[operation] = "Connect the Pip engine to run live white-box probes on a local MLX model."
            return
        }
        if needsLocalMlxChoice {
            errors[operation] = (blackBoxDisclosure ?? "The active provider is a black-box endpoint.")
                + " Use Run Probe on Local MLX to choose a local checkpoint."
            return
        }
        let requestID = UUID()
        runningRequests[operation] = requestID
        errors[operation] = nil
        defer {
            if runningRequests[operation] == requestID {
                runningRequests[operation] = nil
            }
        }
        do {
            switch operation {
            case .tokenize:
                let response = try await transport.tokenizeInternals(try buildTokenizeRequest())
                guard acceptsResult(operation, requestID: requestID) else { return }
                tokenizeResult = response
                statusMessage = Self.summary(response)
            case .logitLens:
                let response = try await transport.runLogitLens(try buildLogitLensRequest())
                guard acceptsResult(operation, requestID: requestID) else { return }
                lensResult = response
                statusMessage = Self.summary(response)
            case .steer:
                let response = try await transport.steerActivations(try buildSteerRequest())
                guard acceptsResult(operation, requestID: requestID) else { return }
                steerResult = response
                statusMessage = Self.summary(response)
            case .saliency:
                let response = try await transport.computeSaliency(try buildSaliencyRequest())
                guard acceptsResult(operation, requestID: requestID) else { return }
                saliencyResult = response
                statusMessage = Self.summary(response)
            }
        } catch let build as BuildError {
            guard acceptsResult(operation, requestID: requestID) else { return }
            errors[operation] = build.description
        } catch {
            guard acceptsResult(operation, requestID: requestID) else { return }
            errors[operation] = Self.describe(error)
        }
    }

    private func acceptsResult(_ operation: LabInternalsOperation, requestID: UUID) -> Bool {
        !Task.isCancelled && runningRequests[operation] == requestID
    }

    // MARK: Summaries

    static func prefix(_ header: LabInternalsHeader) -> String {
        "\(header.provenanceKind.label) · \(header.modelId)"
    }

    public static func summary(_ response: LabInternalsTokenizeResponse) -> String {
        [
            prefix(response.header),
            "\(response.tokenCount) tokens",
            "byte-exact: \(response.bytesConcatExact ? "yes" : "no")",
            "round-trip: \(response.roundtripExact ? "yes" : "no")",
        ].joined(separator: " · ")
    }

    public static func summary(_ response: LabInternalsLogitLensResponse) -> String {
        let check = response.finalLayerCheck
        var parts = [
            prefix(response.header),
            "\(response.layers.count) layers",
            "final-layer Δ=\(check.maxAbsDiff) (\(check.withinTolerance ? "within" : "OUTSIDE") tolerance)",
        ]
        if let layer = response.convergence.firstLayerTop1MatchesFinal {
            parts.append("top-1 settles at block \(layer)")
        }
        return parts.joined(separator: " · ")
    }

    public static func summary(_ response: LabInternalsSteerResponse) -> String {
        let layers = response.layers.map(String.init).joined(separator: ",")
        return [
            prefix(response.header),
            "α=\(response.alpha) @ block \(layers)",
            "α=0 parity: \(response.alphaZeroParity.bitExact ? "bit-exact" : "max Δ \(response.alphaZeroParity.maxAbsDiff)")",
            "max |Δlogit| \(response.logitShift.maxAbsDelta)",
        ].joined(separator: " · ")
    }

    public static func summary(_ response: LabInternalsSaliencyResponse) -> String {
        [
            prefix(response.header),
            "target \(response.target.text.debugDescription)",
            "\(response.objective) = \(response.objectiveValue)",
            "\(response.sequenceLength)/\(response.maxSeqLen) tokens",
        ].joined(separator: " · ")
    }

    static func describe(_ error: Error) -> String {
        if let api = error as? PipChatAPIError {
            return api.description
        }
        return String(describing: error)
    }

    static func trimmed(_ text: String) -> String {
        text.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}
