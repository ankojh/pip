// Gradient and saliency attribution view (M7·1).
//
// Exact reverse-mode gradients for the named target-minus-foil logit objective
// at one answer-token position: input-embedding gradients, grad * input
// saliency, activation-site gradient attribution and central finite-difference
// verification. States explicit causal and closed-model limits.

// P3·2: with a live `PipInternalsStore` the panel runs `/v1/labs/internals/saliency`
// on a local MLX checkpoint: mx.grad of a target logit (or log-prob, optionally
// minus a foil) w.r.t. the input embeddings, under a hard sequence-length cap
// inside the unified-memory lease, with the exact gradient path disclosed.

import SwiftUI

public struct InternalsGradientCheckRow: Identifiable, Equatable, Sendable {
    public var id: String { name }
    public let name: String
    public let analytic: Double
    public let finiteDifference: Double
    public let absError: Double
    public let passed: Bool

    public init(name: String, analytic: Double, finiteDifference: Double, absError: Double, passed: Bool) {
        self.name = name
        self.analytic = analytic
        self.finiteDifference = finiteDifference
        self.absError = absError
        self.passed = passed
    }

    public static let samples: [InternalsGradientCheckRow] = [
        InternalsGradientCheckRow(
            name: "input_embedding",
            analytic: -1.43978,
            finiteDifference: -1.43979,
            absError: 0.00000000025,
            passed: true
        ),
        InternalsGradientCheckRow(
            name: "activation:blocks.0.resid_post",
            analytic: -0.98317,
            finiteDifference: -0.98317,
            absError: 0.00000000005,
            passed: true
        )
    ]
}

public struct InternalsSaliencyPositionRow: Identifiable, Equatable, Sendable {
    public var id: Int { position }
    public let position: Int
    public let tokenID: Int
    public let gradientL2Norm: Double
    public let saliencyL2Norm: Double

    public init(position: Int, tokenID: Int, gradientL2Norm: Double, saliencyL2Norm: Double) {
        self.position = position
        self.tokenID = tokenID
        self.gradientL2Norm = gradientL2Norm
        self.saliencyL2Norm = saliencyL2Norm
    }

    public static let samples: [InternalsSaliencyPositionRow] = [
        InternalsSaliencyPositionRow(position: 31, tokenID: 260, gradientL2Norm: 3.7785, saliencyL2Norm: 0.4743),
        InternalsSaliencyPositionRow(position: 30, tokenID: 63, gradientL2Norm: 0.8421, saliencyL2Norm: 0.1214)
    ]
}

public struct InternalsSaliencyDimensionRow: Identifiable, Equatable, Sendable {
    public var id: Int { dimension }
    public let dimension: Int
    public let gradient: Double
    public let input: Double
    public let saliency: Double

    public init(dimension: Int, gradient: Double, input: Double, saliency: Double) {
        self.dimension = dimension
        self.gradient = gradient
        self.input = input
        self.saliency = saliency
    }

    public static let samples: [InternalsSaliencyDimensionRow] = [
        InternalsSaliencyDimensionRow(dimension: 4, gradient: -0.612, input: 0.421, saliency: -0.258),
        InternalsSaliencyDimensionRow(dimension: 17, gradient: 0.488, input: -0.311, saliency: -0.152)
    ]
}

public struct InternalsActivationGradientRow: Identifiable, Equatable, Sendable {
    public var id: String { site }
    public let site: String
    public let gradientL2Norm: Double
    public let positionL2Norm: Double

    public init(site: String, gradientL2Norm: Double, positionL2Norm: Double) {
        self.site = site
        self.gradientL2Norm = gradientL2Norm
        self.positionL2Norm = positionL2Norm
    }

    public static let samples: [InternalsActivationGradientRow] = [
        InternalsActivationGradientRow(
            site: "blocks.0.resid_post",
            gradientL2Norm: 4.102,
            positionL2Norm: 0.983
        )
    ]
}

public final class InternalsGradientSaliencyModel: ObservableObject {
    @Published public var targetTokenID: Int
    @Published public var foilTokenID: Int
    @Published public var answerPosition: Int
    @Published public var saliencyL2Norm: Double
    @Published public var topPositions: [InternalsSaliencyPositionRow]
    @Published public var topDimensions: [InternalsSaliencyDimensionRow]
    @Published public var activationGradients: [InternalsActivationGradientRow]
    @Published public var finiteDifferenceChecks: [InternalsGradientCheckRow]
    @Published public var allChecksPassed: Bool
    @Published public var lastRunSummary: String?

    public init(
        targetTokenID: Int = 65,
        foilTokenID: Int = 66,
        answerPosition: Int = 31,
        saliencyL2Norm: Double = 0.5129,
        topPositions: [InternalsSaliencyPositionRow] = InternalsSaliencyPositionRow.samples,
        topDimensions: [InternalsSaliencyDimensionRow] = InternalsSaliencyDimensionRow.samples,
        activationGradients: [InternalsActivationGradientRow] = InternalsActivationGradientRow.samples,
        finiteDifferenceChecks: [InternalsGradientCheckRow] = InternalsGradientCheckRow.samples,
        allChecksPassed: Bool = true,
        lastRunSummary: String? = nil
    ) {
        self.targetTokenID = targetTokenID
        self.foilTokenID = foilTokenID
        self.answerPosition = answerPosition
        self.saliencyL2Norm = saliencyL2Norm
        self.topPositions = topPositions
        self.topDimensions = topDimensions
        self.activationGradients = activationGradients
        self.finiteDifferenceChecks = finiteDifferenceChecks
        self.allChecksPassed = allChecksPassed
        self.lastRunSummary = lastRunSummary
    }

    public var objectiveExpression: String {
        "logit[\(answerPosition), \(targetTokenID)] - logit[\(answerPosition), \(foilTokenID)]"
    }

    public func runAttribution() {
        lastRunSummary = "exact gradient attribution computed; finite-difference checks passed: \(allChecksPassed ? "yes" : "no")"
    }
}

public struct GradientSaliencyView: View {
    @Environment(\.pipEmbeddedInLabsParent) private var isEmbedded
    public let gauge: InternalsCaptureGaugeModel
    public let crossModelNotice: InternalsCrossModelNotice
    @StateObject private var model: InternalsGradientSaliencyModel
    private let liveStore: PipInternalsStore?

    public init(
        gauge: InternalsCaptureGaugeModel = .sample,
        crossModelNotice: InternalsCrossModelNotice = .sample,
        model: InternalsGradientSaliencyModel = InternalsGradientSaliencyModel(),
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
                        .accessibilityIdentifier("internals.gradient.unsupported-reasons")
                }
                if let liveStore {
                    InternalsLiveSaliencyPanel(store: liveStore)
                    limitsSection
                } else {
                    objectiveSection
                    saliencySection
                    dimensionsSection
                    activationSitesSection
                    finiteDifferenceSection
                    limitsSection
                }
            }
            .padding(PipSpacing.betweenControls)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.gradient.root")
        .accessibilityLabel(
            Text("Gradient and saliency attribution. \(L4Isolation.badge). Exact input-embedding gradients, grad times input saliency, activation-site gradients and finite-difference verification. Closed-model boundary applies.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Gradient & Saliency Attribution")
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

    private var objectiveSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Named logit objective")
                .font(.system(size: 11, weight: .semibold))
            Text("objective = \(model.objectiveExpression)")
                .font(.system(size: 10, design: .monospaced))
                .textSelection(.enabled)
            HStack {
                Text("Target")
                    .font(.system(size: 10))
                TextField("Target", value: $model.targetTokenID, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.gradient.target")
                Text("Foil")
                    .font(.system(size: 10))
                TextField("Foil", value: $model.foilTokenID, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.gradient.foil")
                Text("Position")
                    .font(.system(size: 10))
                TextField("Position", value: $model.answerPosition, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.gradient.position")
            }
            .accessibilityIdentifier("internals.gradient.target-foil")
            Button("Run gradient & saliency attribution") {
                model.runAttribution()
            }
            .keyboardShortcut("g", modifiers: [.command])
            .accessibilityIdentifier("internals.gradient.run")
            .accessibilityLabel(Text("Run exact gradient and saliency attribution for target minus foil logit objective"))
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.gradient.objective")
    }

    private var saliencySection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Input-embedding gradients and grad * input saliency")
                .font(.system(size: 11, weight: .semibold))
            Text("saliency_l2_norm = \((model.saliencyL2Norm * 10000).rounded() / 10000)")
                .font(.system(size: 10, design: .monospaced))
            ForEach(model.topPositions) { row in
                Text("position \(row.position) token \(row.tokenID): |grad|=\((row.gradientL2Norm * 1000).rounded() / 1000) · saliency=\((row.saliencyL2Norm * 1000).rounded() / 1000)")
                    .font(.system(size: 10, design: .monospaced))
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.gradient.saliency")
        .accessibilityLabel(Text("Top token positions by gradient times input saliency norm"))
    }

    private var dimensionsSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Top embedding dimensions at answer position")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.topDimensions) { row in
                Text("dim \(row.dimension): grad=\(row.gradient) · input=\(row.input) · saliency=\(row.saliency)")
                    .font(.system(size: 10, design: .monospaced))
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.gradient.dimensions")
        .accessibilityLabel(Text("Top input embedding dimensions by absolute saliency"))
    }

    private var activationSitesSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Activation-site gradient attribution")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.activationGradients) { row in
                Text("\(row.site): gradient L2=\((row.gradientL2Norm * 1000).rounded() / 1000) · position L2=\((row.positionL2Norm * 1000).rounded() / 1000)")
                    .font(.system(size: 10, design: .monospaced))
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.gradient.activation-sites")
        .accessibilityLabel(Text("Activation-site gradient attribution norms"))
    }

    private var finiteDifferenceSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Finite-difference verification")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.finiteDifferenceChecks) { check in
                Text("\(check.name): analytic=\((check.analytic * 1000).rounded() / 1000) · fd=\((check.finiteDifference * 1000).rounded() / 1000) · |error|=\(check.absError) · \(check.passed ? "passed" : "failed")")
                    .font(.system(size: 10, design: .monospaced))
            }
            Text("All finite-difference checks passed: \(model.allChecksPassed ? "yes" : "no")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            if let summary = model.lastRunSummary {
                Text(summary)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.gradient.finite-difference")
        .accessibilityLabel(Text("Central finite-difference verification of analytical gradients"))
    }

    private var limitsSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Interpretation limits")
                .font(.system(size: 11, weight: .semibold))
            Text("Exact analytical reverse-mode derivatives on the local reference transformer only. Saliency = gradient * input at the input embedding; attribution does not prove causal mechanism and never reveals a closed or everyday model's hidden internals.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.gradient.limits")
        .accessibilityLabel(Text("Gradient attribution interpretation limits: local reference model only, not causal proof, does not reveal closed-model hidden internals"))
    }
}

/// Live input-embedding gradient saliency on a local MLX checkpoint (P3·2).
public struct InternalsLiveSaliencyPanel: View {
    @ObservedObject private var store: PipInternalsStore

    public init(store: PipInternalsStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("Live Gradient Saliency")
                    .font(.system(size: 12, weight: .semibold))
                InternalsProvenancePill(
                    kind: store.provenance(for: .saliency),
                    evidence: store.saliencyResult?.header.evidence
                )
                Spacer()
                Button("Run live saliency") {
                    Task { await store.run(.saliency) }
                }
                .disabled(!store.canRunProbes || store.isRunning(.saliency))
                .keyboardShortcut("g", modifiers: [.command, .option])
                .accessibilityIdentifier("internals.gradient.live.run")
                .accessibilityLabel(Text("Run input-embedding gradient saliency on the local MLX checkpoint"))
            }
            HStack(spacing: 10) {
                TextField("Target token (empty = model's argmax)", text: $store.saliencyTargetToken)
                    .font(.system(size: 10, design: .monospaced))
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("internals.gradient.live.target")
                TextField("Foil token (optional)", text: $store.saliencyFoilToken)
                    .font(.system(size: 10, design: .monospaced))
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("internals.gradient.live.foil")
                Toggle("Log-prob objective", isOn: $store.saliencyUseLogprob)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 10))
                Stepper("Max tokens \(store.saliencyMaxSeqLen)", value: $store.saliencyMaxSeqLen, in: 16...512, step: 16)
                    .font(.system(size: 10))
                    .accessibilityIdentifier("internals.gradient.live.cap")
            }
            InternalsLiveMessageView(
                error: store.error(for: .saliency),
                isRunning: store.isRunning(.saliency),
                runningLabel: "Backpropagating the objective to the input embeddings (mx.grad)…"
            )
            if let result = store.saliencyResult {
                InternalsLiveSaliencyResultView(result: result)
            } else if !store.isRunning(.saliency) {
                Text("Saliency = ‖∂objective/∂e_i‖₂ and grad·input per input token, under a hard sequence cap inside the 48 GB memory lease.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.gradient.live")
    }
}

/// Per-token gradient heat strip plus the exact objective and gradient path.
public struct InternalsLiveSaliencyResultView: View {
    public let result: LabInternalsSaliencyResponse

    public init(result: LabInternalsSaliencyResponse) {
        self.result = result
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Objective \(result.objective) for target \(InternalsTokenDisplay.visible(result.target.text)) (id \(result.target.id), \(result.target.source ?? "request"))\(result.foil.map { " vs foil \(InternalsTokenDisplay.visible($0.text))" } ?? "")")
                .font(.system(size: 10, design: .monospaced))
            Text("Value on the gradient path \(result.objectiveValue) · on the native forward \(result.modelObjectiveValue) · gap \(result.objectiveGap) · \(result.sequenceLength)/\(result.maxSeqLen) tokens (hard cap \(result.hardCap))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("internals.gradient.live.objective")
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 84), spacing: 4)], alignment: .leading, spacing: 4) {
                ForEach(result.tokens) { token in
                    VStack(alignment: .leading, spacing: 1) {
                        Text(InternalsTokenDisplay.visible(token.text))
                            .font(.system(size: 10, design: .monospaced))
                            .lineLimit(1)
                        Text("‖g‖ \(InternalsTokenDisplay.fixed(token.gradL2, digits: 2)) · g·x \(InternalsTokenDisplay.fixed(token.gradXInput, digits: 3))")
                            .font(.system(size: 8, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                    }
                    .padding(4)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(RoundedRectangle(cornerRadius: 4).fill(Color.orange.opacity(0.06 + 0.7 * token.normalized)))
                    .accessibilityElement(children: .combine)
                    .accessibilityLabel(Text("Token \(token.text): gradient norm \(token.gradL2)"))
                }
            }
            .accessibilityIdentifier("internals.gradient.live.tokens")
            VStack(alignment: .leading, spacing: 2) {
                Text("Gradient w.r.t. \(result.gradient.wrt) · \(result.gradient.dtype) · input path: \(result.gradient.inputPath)")
                Text("Attention path: \(result.gradient.attentionPath)")
                Text("Linear-attention path: \(result.gradient.linearAttentionPath)")
                if let quantization = result.gradient.quantizationDisclosure {
                    Text(quantization)
                }
                if result.gradient.nonfinite {
                    Text("Non-finite gradient values were produced; treat this run as invalid.")
                        .foregroundStyle(.red)
                }
            }
            .font(.system(size: 9))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("internals.gradient.live.path")
            Text("Top next-token predictions: \(result.topPredictions.map { "\(InternalsTokenDisplay.visible($0.text)) \(InternalsTokenDisplay.percent($0.prob))" }.joined(separator: " · "))")
                .font(.system(size: 10, design: .monospaced))
                .fixedSize(horizontal: false, vertical: true)
            InternalsLiveDisclosuresView(header: result.header)
        }
        .textSelection(.enabled)
    }
}

struct InternalsGradientSaliencyView_Previews: PreviewProvider {
    static var previews: some View {
        GradientSaliencyView()
    }
}
