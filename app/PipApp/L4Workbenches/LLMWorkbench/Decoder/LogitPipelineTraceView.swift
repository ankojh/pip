// Ordered deterministic decoder pipeline trace (M7·3).
//
// Mirrors `pip_workbenches.decoder.processors.PIPELINE_STAGE_ORDER` and exposes
// per-step telemetry: token position, vocabulary axes, pre/post-mask nat and
// bit units, Shannon entropy, top-k margin, truncation/EOS failures and the
// permanent margin-is-not-certainty notice.
//
// P3·1: `init(liveStore:)` renders the live ordered/toggleable processor
// pipeline (`DecoderLiveTracePanel`) backed by `/v1/labs/decoder/trace`; the
// default init keeps the M7·3 sample telemetry.

import SwiftUI

public enum DecoderPipelineStage: String, CaseIterable, Identifiable, Codable, Sendable {
    case rawLogits = "raw_logits"
    case logitBias = "logit_bias"
    case supportedGrammarMask = "supported_grammar_mask"
    case sampling = "sampling"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .rawLogits: return "Raw logits"
        case .logitBias: return "Logit bias"
        case .supportedGrammarMask: return "Supported grammar mask"
        case .sampling: return "Sampling"
        }
    }

    public var detail: String {
        switch self {
        case .rawLogits:
            return "Deterministic next-token logits from the real local backend."
        case .logitBias:
            return "Finite token-id additive bias; exact no-op when empty."
        case .supportedGrammarMask:
            return "Finite JSON literal subset mask; unsupported constructs fail closed."
        case .sampling:
            return "Repetition/presence penalty, temperature, top-k, top-p, min-p, seeded RNG or greedy."
        }
    }

    public var accessibilityIdentifier: String {
        "decoder.pipeline.stage.\(rawValue)"
    }
}

public struct DecoderStepTelemetryRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let tokenPosition: Int
    public let vocabularyAxes: [String]
    public let preMaskNats: Double
    public let preMaskBits: Double
    public let postMaskNats: Double
    public let postMaskBits: Double
    public let entropyNats: Double
    public let entropyBits: Double
    public let topKMargin: Double
    public let selectedTokenId: Int?
    public let selectedProbability: Double?
    public let endedOnEos: Bool
    public let truncated: Bool
    public let failureReason: String?

    public init(
        id: String,
        tokenPosition: Int,
        vocabularyAxes: [String],
        preMaskNats: Double,
        preMaskBits: Double,
        postMaskNats: Double,
        postMaskBits: Double,
        entropyNats: Double,
        entropyBits: Double,
        topKMargin: Double,
        selectedTokenId: Int?,
        selectedProbability: Double?,
        endedOnEos: Bool,
        truncated: Bool,
        failureReason: String?
    ) {
        self.id = id
        self.tokenPosition = tokenPosition
        self.vocabularyAxes = vocabularyAxes
        self.preMaskNats = preMaskNats
        self.preMaskBits = preMaskBits
        self.postMaskNats = postMaskNats
        self.postMaskBits = postMaskBits
        self.entropyNats = entropyNats
        self.entropyBits = entropyBits
        self.topKMargin = topKMargin
        self.selectedTokenId = selectedTokenId
        self.selectedProbability = selectedProbability
        self.endedOnEos = endedOnEos
        self.truncated = truncated
        self.failureReason = failureReason
    }
}

public struct LogitPipelineTraceModel: Equatable, Sendable {
    public static let stageOrder: [DecoderPipelineStage] = DecoderPipelineStage.allCases
    public static let marginDisclaimer = DecoderLabRegistration.marginDisclaimer
    public static let grammarSubsetNote =
        "Supported subset: closed ordered object of finite string/integer/boolean/literal fields; arbitrary strings, arrays, nested objects, optional fields, oneOf/anyOf and additionalProperties=true are unsupported with an explicit reason."

    public let runtimeSchemaValidation: Bool
    public let traceBound: String
    public let rows: [DecoderStepTelemetryRow]

    public init(
        runtimeSchemaValidation: Bool = true,
        traceBound: String = "Bounded capture: <=64 steps / <=32 KB, raw tensors excluded · raw logits excluded",
        rows: [DecoderStepTelemetryRow] = LogitPipelineTraceModel.sampleRows()
    ) {
        self.runtimeSchemaValidation = runtimeSchemaValidation
        self.traceBound = traceBound
        self.rows = rows
    }

    public static func sampleRows() -> [DecoderStepTelemetryRow] {
        [
            DecoderStepTelemetryRow(
                id: "step-0",
                tokenPosition: 69,
                vocabularyAxes: ["batch", "vocab"],
                preMaskNats: 20.20,
                preMaskBits: 29.15,
                postMaskNats: -0.05,
                postMaskBits: -0.08,
                entropyNats: 1.0e-5,
                entropyBits: 1.4e-5,
                topKMargin: 0.0,
                selectedTokenId: 123,
                selectedProbability: 1.0,
                endedOnEos: false,
                truncated: false,
                failureReason: nil
            ),
            DecoderStepTelemetryRow(
                id: "step-1",
                tokenPosition: 90,
                vocabularyAxes: ["batch", "vocab"],
                preMaskNats: 19.68,
                preMaskBits: 28.39,
                postMaskNats: 0.26,
                postMaskBits: 0.38,
                entropyNats: 0.0,
                entropyBits: 0.0,
                topKMargin: 0.0,
                selectedTokenId: 257,
                selectedProbability: 1.0,
                endedOnEos: true,
                truncated: false,
                failureReason: nil
            )
        ]
    }
}

public struct LogitPipelineTraceView: View {
    public let model: LogitPipelineTraceModel
    private let liveStore: PipDecoderLabStore?

    public init(model: LogitPipelineTraceModel = LogitPipelineTraceModel()) {
        self.model = model
        self.liveStore = nil
    }

    /// Live P3·1 pipeline backed by `/v1/labs/decoder/trace`.
    public init(liveStore: PipDecoderLabStore) {
        self.model = LogitPipelineTraceModel()
        self.liveStore = liveStore
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let liveStore {
                    DecoderLiveTracePanel(store: liveStore)
                    Divider()
                    liveNotices
                } else {
                    header
                    stageOrder
                    telemetryTable
                    notices
                }
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.pipeline.root")
        .accessibilityLabel(
            Text("Ordered deterministic decoder pipeline trace. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Stages run raw logits, logit bias, supported grammar mask, then sampling.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Ordered logit pipeline")
                .font(.system(size: 15, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
            Spacer()
            Text("deterministic · ordered")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var stageOrder: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Stage order (fixed)")
                .font(.system(size: 12, weight: .semibold))
            ForEach(Array(LogitPipelineTraceModel.stageOrder.enumerated()), id: \.element.id) { index, stage in
                HStack(alignment: .top, spacing: 8) {
                    Text("\(index + 1)")
                        .font(.system(size: 11, weight: .semibold, design: .monospaced))
                        .frame(width: 20)
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(stage.rawValue) · \(stage.title)")
                            .font(.system(size: 11, weight: .medium))
                        Text(stage.detail)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier(stage.accessibilityIdentifier)
                .accessibilityLabel(Text("Stage \(index + 1): \(stage.title)"))
            }
        }
    }

    private var telemetryTable: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Per-step telemetry")
                .font(.system(size: 12, weight: .semibold))
            ForEach(model.rows) { row in
                VStack(alignment: .leading, spacing: 4) {
                    Text("token_position \(row.tokenPosition) · vocab axes [\(row.vocabularyAxes.joined(separator: ", "))]")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                    Text("pre-mask: \(String(format: "%.4f", row.preMaskNats)) nats / \(String(format: "%.4f", row.preMaskBits)) bits")
                        .font(.system(size: 10, design: .monospaced))
                    Text("post-mask: \(String(format: "%.4f", row.postMaskNats)) nats / \(String(format: "%.4f", row.postMaskBits)) bits")
                        .font(.system(size: 10, design: .monospaced))
                    Text("Shannon entropy: \(String(format: "%.4f", row.entropyNats)) nats / \(String(format: "%.4f", row.entropyBits)) bits")
                        .font(.system(size: 10, design: .monospaced))
                    Text("top-k margin: \(String(format: "%.4f", row.topKMargin))")
                        .font(.system(size: 10, design: .monospaced))
                    Text("selected token: \(row.selectedTokenId.map { String($0) } ?? "none") · p=\(row.selectedProbability.map { String(format: "%.4f", $0) } ?? "n/a")")
                        .font(.system(size: 10, design: .monospaced))
                    if row.endedOnEos {
                        Text("EOS reached")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                    }
                    if row.truncated {
                        Text("Truncated at max tokens")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.orange)
                    }
                    if let failure = row.failureReason {
                        Text("Failure: \(failure)")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.red)
                            .accessibilityIdentifier("decoder.pipeline.failure")
                    }
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("decoder.pipeline.step.\(row.tokenPosition)")
                .accessibilityLabel(Text("Token position \(row.tokenPosition) telemetry"))
            }
        }
    }

    private var liveNotices: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(
                LogitPipelineTraceModel.marginDisclaimer,
                systemImage: "exclamationmark.triangle"
            )
            .font(.system(size: 11))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("decoder.pipeline.live.margin-disclaimer")
            .accessibilityLabel(Text("Margin is not grounding certainty. \(LogitPipelineTraceModel.marginDisclaimer)"))
            Text("Live pipeline: processors run in the order shown; the grammar stage masks illegal tokens exactly and the output is re-validated against the schema after decoding. Sampling is Gumbel-max with a per-step noise vector from the fixed seed, so toggling one processor gives an apples-to-apples diff.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.pipeline.live.notes")
        }
    }

    private var notices: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(
                LogitPipelineTraceModel.marginDisclaimer,
                systemImage: "exclamationmark.triangle"
            )
            .font(.system(size: 11))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("decoder.pipeline.margin-disclaimer")
            .accessibilityLabel(Text("Margin is not grounding certainty. \(LogitPipelineTraceModel.marginDisclaimer)"))

            Text("Final runtime schema validation: \(model.runtimeSchemaValidation ? "enabled" : "disabled")")
                .font(.system(size: 11, weight: .medium))
                .accessibilityIdentifier("decoder.pipeline.runtime-validation")

            Text(LogitPipelineTraceModel.grammarSubsetNote)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.pipeline.grammar-subset")

            Text(model.traceBound)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("decoder.pipeline.bounded-capture")
        }
    }
}

struct LogitPipelineTraceView_Previews: PreviewProvider {
    static var previews: some View {
        LogitPipelineTraceView()
    }
}
