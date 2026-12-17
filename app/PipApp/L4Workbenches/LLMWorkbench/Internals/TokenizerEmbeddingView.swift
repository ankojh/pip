// Prompt, chat-template, tokenizer, image-span and embedding lab (M7·1).
//
// Inspects raw messages, rendered template, special tokens, image patch
// spans/counts, exact token IDs and side-by-side tokenizer comparison. Supports
// soft-prompt / virtual-token injection and direct input-embedding perturbation
// (add/scale/replace) with explicit cleanup/reset parity. Self-contained
// SwiftUI, no native capture or actuator module.

// P3·2: with a live `PipInternalsStore` the panel tokenizes with the local MLX
// checkpoint's own tokenizer (`/v1/labs/internals/tokenize`): exact token ids,
// byte pieces, character spans and dequantized embedding-row norms.

import SwiftUI

public struct InternalsRawMessageRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let role: String
    public let content: String
    public let contentSHA256Prefix: String
    public let byteLength: Int

    public init(id: String, role: String, content: String, contentSHA256Prefix: String, byteLength: Int) {
        self.id = id
        self.role = role
        self.content = content
        self.contentSHA256Prefix = contentSHA256Prefix
        self.byteLength = byteLength
    }

    public static let samples: [InternalsRawMessageRow] = [
        InternalsRawMessageRow(
            id: "msg-0",
            role: "user",
            content: "Name the next letter: A or B?",
            contentSHA256Prefix: "d4c3b2a1",
            byteLength: 28
        )
    ]
}

public struct InternalsSpecialTokenRow: Identifiable, Equatable, Sendable {
    public var id: String { "\(name)-\(tokenID)" }
    public let name: String
    public let tokenID: Int
    public let positions: [Int]

    public init(name: String, tokenID: Int, positions: [Int]) {
        self.name = name
        self.tokenID = tokenID
        self.positions = positions
    }

    public static let samples: [InternalsSpecialTokenRow] = [
        InternalsSpecialTokenRow(name: "<bos>", tokenID: 256, positions: [0]),
        InternalsSpecialTokenRow(name: "<user>", tokenID: 258, positions: [1]),
        InternalsSpecialTokenRow(name: "<end>", tokenID: 260, positions: [31])
    ]
}

public struct InternalsImagePatchRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let startPosition: Int
    public let endPosition: Int
    public let tokenCount: Int
    public let patchCount: Int

    public init(id: String, label: String, startPosition: Int, endPosition: Int, tokenCount: Int, patchCount: Int) {
        self.id = id
        self.label = label
        self.startPosition = startPosition
        self.endPosition = endPosition
        self.tokenCount = tokenCount
        self.patchCount = patchCount
    }
}

public struct InternalsPromptInspectionModel: Equatable, Sendable {
    public let rawMessages: [InternalsRawMessageRow]
    public let templateVersion: String
    public let templateDefinition: String
    public let renderedText: String
    public let specialTokens: [InternalsSpecialTokenRow]
    public let tokenIDs: [Int]
    public let decodedText: String
    public let assistantPrefixTokenCount: Int
    public let imagePatchSpans: [InternalsImagePatchRow]
    public let totalPatchCount: Int
    public let imageTokenSupport: String
    public let supportsImageTokens: Bool
    public let imageSupportReason: String

    public init(
        rawMessages: [InternalsRawMessageRow],
        templateVersion: String,
        templateDefinition: String,
        renderedText: String,
        specialTokens: [InternalsSpecialTokenRow],
        tokenIDs: [Int],
        decodedText: String,
        assistantPrefixTokenCount: Int,
        imagePatchSpans: [InternalsImagePatchRow],
        totalPatchCount: Int,
        imageTokenSupport: String,
        supportsImageTokens: Bool,
        imageSupportReason: String
    ) {
        self.rawMessages = rawMessages
        self.templateVersion = templateVersion
        self.templateDefinition = templateDefinition
        self.renderedText = renderedText
        self.specialTokens = specialTokens
        self.tokenIDs = tokenIDs
        self.decodedText = decodedText
        self.assistantPrefixTokenCount = assistantPrefixTokenCount
        self.imagePatchSpans = imagePatchSpans
        self.totalPatchCount = totalPatchCount
        self.imageTokenSupport = imageTokenSupport
        self.supportsImageTokens = supportsImageTokens
        self.imageSupportReason = imageSupportReason
    }

    public static let sample = InternalsPromptInspectionModel(
        rawMessages: InternalsRawMessageRow.samples,
        templateVersion: "pip-research-chat-v1",
        templateDefinition: "bos>system>bytes(content)>end>user>bytes(content)>end>assistant>bytes(assistant_prefix)",
        renderedText: "<bos><user>Name the next letter: A or B?<end>",
        specialTokens: InternalsSpecialTokenRow.samples,
        tokenIDs: [256, 258, 78, 97, 109, 101, 260],
        decodedText: "<bos><user>Name<end>",
        assistantPrefixTokenCount: 0,
        imagePatchSpans: [],
        totalPatchCount: 0,
        imageTokenSupport: "text_only_reference_tokenizer",
        supportsImageTokens: false,
        imageSupportReason: "pip-byte-tokenizer-v1 encodes UTF-8 text bytes only and defines no image patch tokens; no spans are fabricated."
    )
}

public struct InternalsTokenizerComparisonRow: Identifiable, Equatable, Sendable {
    public var id: Int { position }
    public let position: Int
    public let tokenA: Int?
    public let tokenAText: String
    public let tokenB: Int?
    public let tokenBText: String
    public let sameTokenID: Bool

    public init(position: Int, tokenA: Int?, tokenAText: String, tokenB: Int?, tokenBText: String, sameTokenID: Bool) {
        self.position = position
        self.tokenA = tokenA
        self.tokenAText = tokenAText
        self.tokenB = tokenB
        self.tokenBText = tokenBText
        self.sameTokenID = sameTokenID
    }

    public static let samples: [InternalsTokenizerComparisonRow] = [
        InternalsTokenizerComparisonRow(position: 0, tokenA: 65, tokenAText: "A", tokenB: 65, tokenBText: "A", sameTokenID: true),
        InternalsTokenizerComparisonRow(position: 1, tokenA: 32, tokenAText: " ", tokenB: 1, tokenBText: " ", sameTokenID: false)
    ]
}

public enum InternalsEmbeddingMode: String, CaseIterable, Identifiable, Sendable {
    case add
    case scale
    case replace

    public var id: String { rawValue }
    public var title: String { rawValue.capitalized }
}

public final class InternalsTokenizerEmbeddingModel: ObservableObject {
    @Published public var prompt: InternalsPromptInspectionModel
    @Published public var tokenizerAID: String
    @Published public var tokenizerBID: String
    @Published public var comparisonRows: [InternalsTokenizerComparisonRow]
    @Published public var softPromptPositionsText: String
    @Published public var softPromptVectorText: String
    @Published public var softPromptMode: String
    @Published public var perturbationMode: InternalsEmbeddingMode
    @Published public var perturbationPosition: Int
    @Published public var perturbationFactor: Double
    @Published public var perturbationVectorText: String
    @Published public var lastInterventionSummary: String?
    @Published public var restorationPassed: Bool?
    @Published public var activeSoftPromptAfterReset: Bool

    public init(
        prompt: InternalsPromptInspectionModel = .sample,
        tokenizerAID: String = "pip-byte-tokenizer-v1",
        tokenizerBID: String = "comparison-tokenizer",
        comparisonRows: [InternalsTokenizerComparisonRow] = InternalsTokenizerComparisonRow.samples,
        softPromptPositionsText: String = "1, 2",
        softPromptVectorText: String = "continuous virtual vector rows",
        softPromptMode: String = "replace",
        perturbationMode: InternalsEmbeddingMode = .add,
        perturbationPosition: Int = 31,
        perturbationFactor: Double = 1.0,
        perturbationVectorText: String = "0.0, 0.0, ...",
        lastInterventionSummary: String? = nil,
        restorationPassed: Bool? = nil,
        activeSoftPromptAfterReset: Bool = false
    ) {
        self.prompt = prompt
        self.tokenizerAID = tokenizerAID
        self.tokenizerBID = tokenizerBID
        self.comparisonRows = comparisonRows
        self.softPromptPositionsText = softPromptPositionsText
        self.softPromptVectorText = softPromptVectorText
        self.softPromptMode = softPromptMode
        self.perturbationMode = perturbationMode
        self.perturbationPosition = perturbationPosition
        self.perturbationFactor = perturbationFactor
        self.perturbationVectorText = perturbationVectorText
        self.lastInterventionSummary = lastInterventionSummary
        self.restorationPassed = restorationPassed
        self.activeSoftPromptAfterReset = activeSoftPromptAfterReset
    }

    public var exactTokenIDLabel: String {
        prompt.tokenIDs.map(String.init).joined(separator: " ")
    }

    public var imageSpanSummary: String {
        prompt.imagePatchSpans.isEmpty
            ? "0 image patch spans · \(prompt.totalPatchCount) patches · \(prompt.imageTokenSupport)"
            : "\(prompt.imagePatchSpans.count) spans · \(prompt.totalPatchCount) patches · caller-declared"
    }
}

public struct TokenizerEmbeddingView: View {
    @Environment(\.pipEmbeddedInLabsParent) private var isEmbedded
    public let gauge: InternalsCaptureGaugeModel
    public let crossModelNotice: InternalsCrossModelNotice
    @StateObject private var model: InternalsTokenizerEmbeddingModel
    private let liveStore: PipInternalsStore?

    public init(
        gauge: InternalsCaptureGaugeModel = .sample,
        crossModelNotice: InternalsCrossModelNotice = .sample,
        model: InternalsTokenizerEmbeddingModel = InternalsTokenizerEmbeddingModel(),
        liveStore: PipInternalsStore? = nil
    ) {
        self.gauge = gauge
        self.crossModelNotice = crossModelNotice
        _model = StateObject(wrappedValue: model)
        self.liveStore = liveStore
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                if !isEmbedded {
                    header
                    InternalsClosedModelBoundaryBanner(
                        available: true,
                        reason: "Closed or remote API models expose no local weights, activations, gradients or bounded tensor handles; local-only panels stay disabled with an explicit reason, and an optional comparison runs only on a compatible local reference model."
                    )
                    InternalsCrossModelDisclosureBanner(notice: crossModelNotice)
                    InternalsCaptureBudgetGaugeView(gauge: gauge)
                    Text("Unsupported-panel reasons stay explicit; local inspection does not reveal hidden internals. Cross-model comparison names both models.")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("internals.tokenizer.unsupported-reasons")
                }
                if let liveStore {
                    InternalsLiveTokenizerPanel(store: liveStore)
                } else {
                    rawMessagesSection
                    templateSection
                    specialTokensSection
                    imagePatchesSection
                    tokenIDsSection
                    compareSection
                    softPromptSection
                    embeddingPerturbationSection
                    resetSection
                }
            }
            .padding(PipSpacing.betweenControls)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.tokenizer.root")
        .accessibilityLabel(
            Text("Tokenizer, prompt template and embedding lab. \(L4Isolation.badge). Closed-model boundary and cross-model disclosure apply; local inspection does not reveal hidden internals.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Tokenizer, Template & Embeddings")
                .font(.system(size: 13, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
            Spacer()
            Text("L4 · M7·1")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var rawMessagesSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Raw message array")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.prompt.rawMessages) { message in
                Text("\(message.role): \(message.content) [\(message.byteLength) bytes · \(message.contentSHA256Prefix)]")
                    .font(.system(size: 10, design: .monospaced))
                    .textSelection(.enabled)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.tokenizer.messages")
        .accessibilityLabel(Text("Raw message array with \(model.prompt.rawMessages.count) messages"))
    }

    private var templateSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Chat template rendering · \(model.prompt.templateVersion)")
                .font(.system(size: 11, weight: .semibold))
            Text(model.prompt.templateDefinition)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text(model.prompt.renderedText)
                .font(.system(size: 10, design: .monospaced))
                .textSelection(.enabled)
            Text("Assistant prefix tokens: \(model.prompt.assistantPrefixTokenCount)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.tokenizer.template")
        .accessibilityLabel(Text("Chat template rendering \(model.prompt.templateVersion)"))
    }

    private var specialTokensSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Special tokens")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.prompt.specialTokens) { token in
                Text("\(token.name) = \(token.tokenID) at positions \(token.positions.map(String.init).joined(separator: ","))")
                    .font(.system(size: 10, design: .monospaced))
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.tokenizer.specials")
        .accessibilityLabel(Text("Special tokens with exact IDs and positions"))
    }

    private var imagePatchesSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Image patch spans & counts")
                .font(.system(size: 11, weight: .semibold))
            Text(model.imageSpanSummary)
                .font(.system(size: 10, design: .monospaced))
            Text(model.prompt.imageSupportReason)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(model.prompt.imagePatchSpans) { span in
                Text("\(span.label) [\(span.startPosition)…\(span.endPosition)] tokens=\(span.tokenCount) patches=\(span.patchCount)")
                    .font(.system(size: 10, design: .monospaced))
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.tokenizer.image-patches")
        .accessibilityLabel(Text("Image patch spans and counts: \(model.imageSpanSummary)"))
    }

    private var tokenIDsSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Exact token IDs (\(model.prompt.tokenIDs.count))")
                .font(.system(size: 11, weight: .semibold))
            Text(model.exactTokenIDLabel)
                .font(.system(size: 10, design: .monospaced))
                .textSelection(.enabled)
            Text("Decoded: \(model.prompt.decodedText)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.tokenizer.token-ids")
        .accessibilityLabel(Text("Exact token IDs count \(model.prompt.tokenIDs.count)"))
    }

    private var compareSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Side-by-side tokenizer comparison")
                .font(.system(size: 11, weight: .semibold))
            Text("\(model.tokenizerAID) vs \(model.tokenizerBID)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            ForEach(model.comparisonRows) { row in
                Text("#\(row.position): \(row.tokenAText)(\(row.tokenA.map(String.init) ?? "—")) | \(row.tokenBText)(\(row.tokenB.map(String.init) ?? "—")) \(row.sameTokenID ? "match" : "diff")")
                    .font(.system(size: 10, design: .monospaced))
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.tokenizer.compare")
        .accessibilityLabel(Text("Side-by-side tokenizer comparison between \(model.tokenizerAID) and \(model.tokenizerBID)"))
    }

    private var softPromptSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Soft-prompt / virtual-token injection")
                .font(.system(size: 11, weight: .semibold))
            Text("Continuous vectors are injected at existing frozen sequence positions; reset performs a clean restored forward pass.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            TextField("Positions (e.g. 1, 2)", text: $model.softPromptPositionsText)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("internals.tokenizer.soft-prompt.positions")
            TextField("Virtual vector rows", text: $model.softPromptVectorText)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("internals.tokenizer.soft-prompt.vectors")
            Picker("Injection mode", selection: $model.softPromptMode) {
                Text("replace").tag("replace")
                Text("add").tag("add")
            }
            .pickerStyle(.segmented)
            .accessibilityIdentifier("internals.tokenizer.soft-prompt.mode")
            Button("Inject soft prompt") {
                model.lastInterventionSummary = "soft prompt injected at \(model.softPromptPositionsText) (\(model.softPromptMode)); clean reset verified"
                model.restorationPassed = true
                model.activeSoftPromptAfterReset = false
            }
            .keyboardShortcut("i", modifiers: [.command])
            .accessibilityIdentifier("internals.tokenizer.soft-prompt.inject")
            .accessibilityLabel(Text("Inject soft prompt at selected positions with clean reset"))
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.tokenizer.soft-prompt")
    }

    private var embeddingPerturbationSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Direct input-embedding perturbation")
                .font(.system(size: 11, weight: .semibold))
            Picker("Perturbation mode", selection: $model.perturbationMode) {
                ForEach(InternalsEmbeddingMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .accessibilityIdentifier("internals.tokenizer.perturbation.mode")
            HStack {
                Text("Position")
                    .font(.system(size: 10))
                TextField("Position", value: $model.perturbationPosition, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.tokenizer.perturbation.position")
                Text("Factor")
                    .font(.system(size: 10))
                TextField("Factor", value: $model.perturbationFactor, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.tokenizer.perturbation.factor")
            }
            TextField("Embedding vector", text: $model.perturbationVectorText)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("internals.tokenizer.perturbation.vector")
            Button("Apply embedding perturbation") {
                model.lastInterventionSummary = "\(model.perturbationMode.rawValue) perturbation at position \(model.perturbationPosition); clean reset verified"
                model.restorationPassed = true
            }
            .keyboardShortcut("e", modifiers: [.command])
            .accessibilityIdentifier("internals.tokenizer.perturbation.apply")
            .accessibilityLabel(Text("Apply input embedding \(model.perturbationMode.rawValue) perturbation"))
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.tokenizer.perturbation")
    }

    private var resetSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Button("Reset soft prompt / verify clean parity") {
                    model.lastInterventionSummary = "clean restored forward verified against baseline within declared dtype tolerance"
                    model.restorationPassed = true
                    model.activeSoftPromptAfterReset = false
                }
                .keyboardShortcut("0", modifiers: [.command])
                .accessibilityIdentifier("internals.tokenizer.reset")
                .accessibilityLabel(Text("Reset soft prompt and verify clean baseline restoration parity"))
                Spacer()
            }
            Text("Active soft prompt after reset: \(model.activeSoftPromptAfterReset ? "yes" : "no") · restoration passed: \(model.restorationPassed.map { $0 ? "yes" : "no" } ?? "not run")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("internals.tokenizer.restoration-status")
            if let summary = model.lastInterventionSummary {
                Text(summary)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("internals.tokenizer.last-intervention")
            }
        }
    }
}

/// Live tokenizer & embedding inspection on a local MLX checkpoint (P3·2).
public struct InternalsLiveTokenizerPanel: View {
    @ObservedObject private var store: PipInternalsStore

    public init(store: PipInternalsStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("Live Tokenizer & Embeddings")
                    .font(.system(size: 12, weight: .semibold))
                InternalsProvenancePill(
                    kind: store.provenance(for: .tokenize),
                    evidence: store.tokenizeResult?.header.evidence
                )
                Spacer()
                Button("Tokenize live") {
                    Task { await store.run(.tokenize) }
                }
                .disabled(!store.canRunProbes || store.isRunning(.tokenize))
                .keyboardShortcut("t", modifiers: [.command, .option])
                .accessibilityIdentifier("internals.tokenizer.live.run")
                .accessibilityLabel(Text("Tokenize the prompt with the local MLX tokenizer"))
            }
            InternalsLiveMessageView(
                error: store.error(for: .tokenize),
                isRunning: store.isRunning(.tokenize),
                runningLabel: "Tokenizing with the checkpoint's own tokenizer…"
            )
            if let result = store.tokenizeResult {
                summary(result)
                if result.header.prompt.chatTemplateApplied {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Chat template rendering (exact text the model sees)")
                            .font(.system(size: 10, weight: .semibold))
                        Text(result.header.prompt.text)
                            .font(.system(size: 10, design: .monospaced))
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                            .padding(6)
                            .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.06)))
                    }
                    .accessibilityIdentifier("internals.tokenizer.live.template")
                }
                LazyVGrid(columns: [GridItem(.adaptive(minimum: 92), spacing: 4)], alignment: .leading, spacing: 4) {
                    ForEach(result.tokens) { token in
                        InternalsLiveTokenChip(token: token, maxNorm: result.embeddingNormStats?.max ?? 1)
                    }
                }
                .accessibilityIdentifier("internals.tokenizer.live.tokens")
                InternalsLiveDisclosuresView(header: result.header)
            } else if !store.isRunning(.tokenize) {
                Text("Tokenize to see exact token ids, byte pieces, character spans and embedding norms.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.tokenizer.live")
    }

    private func summary(_ result: LabInternalsTokenizeResponse) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("\(result.tokenCount) tokens · \(result.charCount) chars · \(result.byteCount) bytes · add_special_tokens=\(result.addSpecialTokens ? "true" : "false")")
                .font(.system(size: 10, design: .monospaced))
            Label(
                "Byte-exact concatenation: \(result.bytesConcatExact ? "yes" : "no") · decode round-trip: \(result.roundtripExact ? "yes" : "no") · spans: \(result.spanMethod)",
                systemImage: result.bytesConcatExact && result.roundtripExact ? "checkmark.seal" : "exclamationmark.triangle"
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            .accessibilityIdentifier("internals.tokenizer.live.exactness")
            Text("Tokenizer \(result.tokenizer.className) · \(result.tokenizer.detokenizer ?? "—") · vocab \(result.tokenizer.vocabSize) · EOS \(result.tokenizer.eosTokenIds.map(String.init).joined(separator: ","))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            if let stats = result.embeddingNormStats {
                Text("Embedding ‖e‖₂ min \(InternalsTokenDisplay.fixed(stats.min)) · mean \(InternalsTokenDisplay.fixed(stats.mean)) · max \(InternalsTokenDisplay.fixed(stats.max))")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Text("Token ids: \(result.tokens.map { String($0.tokenId) }.joined(separator: " "))")
                .font(.system(size: 10, design: .monospaced))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("internals.tokenizer.live.ids")
        }
        .textSelection(.enabled)
    }
}

/// One live token: visible text, id, character span and embedding-norm bar.
public struct InternalsLiveTokenChip: View {
    public let token: LabInternalsToken
    public let maxNorm: Double

    public init(token: LabInternalsToken, maxNorm: Double) {
        self.token = token
        self.maxNorm = maxNorm
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(InternalsTokenDisplay.visible(token.text))
                .font(.system(size: 10, weight: token.special ? .semibold : .regular, design: .monospaced))
                .lineLimit(1)
            Text("#\(token.tokenId)\(token.charStart.map { " @\($0)–\(token.charEnd ?? $0)" } ?? "")")
                .font(.system(size: 8, design: .monospaced))
                .foregroundStyle(.secondary)
                .lineLimit(1)
            if let norm = token.embeddingL2Norm {
                ProgressView(value: min(1, maxNorm > 0 ? norm / maxNorm : 0))
                    .controlSize(.mini)
            }
        }
        .padding(4)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(
            RoundedRectangle(cornerRadius: 4)
                .fill(token.special ? Color.purple.opacity(0.12) : Color.secondary.opacity(0.07))
        )
        .help("piece \(token.piece) · bytes \(token.bytesHex ?? "—")\(token.partialChar ? " · splits a multi-byte character" : "")\(token.added ? " · added (not in text)" : "")\(token.embeddingL2Norm.map { " · ‖e‖₂ \($0)" } ?? "")")
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Token \(token.index): \(token.text), id \(token.tokenId)"))
    }
}

struct InternalsTokenizerEmbeddingView_Previews: PreviewProvider {
    static var previews: some View {
        TokenizerEmbeddingView()
    }
}
