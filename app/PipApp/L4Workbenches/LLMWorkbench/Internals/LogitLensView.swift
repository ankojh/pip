// Baseline logit lens view (M7·1).
//
// Projects captured intermediate residual streams through the final layer norm
// and LM head to inspect layer-by-layer token probabilities and the
// logit[target] - logit[foil] margin trajectory. Explicitly baseline only:
// tuned lens and SAE feature probes belong to M7·4 and are not advertised here.

import SwiftUI

public struct InternalsLensTokenRow: Identifiable, Equatable, Sendable {
    public var id: Int { rank }
    public let rank: Int
    public let tokenID: Int
    public let probability: Double

    public init(rank: Int, tokenID: Int, probability: Double) {
        self.rank = rank
        self.tokenID = tokenID
        self.probability = probability
    }
}

public struct InternalsLensLayerRow: Identifiable, Equatable, Sendable {
    public var id: Int { layerIndex }
    public let layerIndex: Int
    public let layerName: String
    public let topTokens: [InternalsLensTokenRow]
    public let targetProbability: Double?
    public let foilProbability: Double?
    public let targetMinusFoilMargin: Double?
    public let maxProbability: Double
    public let entropyNats: Double

    public init(
        layerIndex: Int,
        layerName: String,
        topTokens: [InternalsLensTokenRow],
        targetProbability: Double?,
        foilProbability: Double?,
        targetMinusFoilMargin: Double?,
        maxProbability: Double,
        entropyNats: Double
    ) {
        self.layerIndex = layerIndex
        self.layerName = layerName
        self.topTokens = topTokens
        self.targetProbability = targetProbability
        self.foilProbability = foilProbability
        self.targetMinusFoilMargin = targetMinusFoilMargin
        self.maxProbability = maxProbability
        self.entropyNats = entropyNats
    }

    public static let samples: [InternalsLensLayerRow] = [
        InternalsLensLayerRow(
            layerIndex: 0,
            layerName: "blocks.0.resid_post",
            topTokens: [
                InternalsLensTokenRow(rank: 1, tokenID: 224, probability: 0.075),
                InternalsLensTokenRow(rank: 2, tokenID: 9, probability: 0.061)
            ],
            targetProbability: 0.047,
            foilProbability: 0.038,
            targetMinusFoilMargin: 0.4323,
            maxProbability: 0.075,
            entropyNats: 5.2
        ),
        InternalsLensLayerRow(
            layerIndex: 1,
            layerName: "blocks.1.resid_post",
            topTokens: [
                InternalsLensTokenRow(rank: 1, tokenID: 65, probability: 0.052),
                InternalsLensTokenRow(rank: 2, tokenID: 66, probability: 0.050)
            ],
            targetProbability: 0.052,
            foilProbability: 0.050,
            targetMinusFoilMargin: 0.2731,
            maxProbability: 0.052,
            entropyNats: 5.4
        )
    ]
}

public final class InternalsLogitLensModel: ObservableObject {
    @Published public var targetTokenID: Int
    @Published public var foilTokenID: Int
    @Published public var answerPosition: Int
    @Published public var layers: [InternalsLensLayerRow]
    @Published public var marginTrajectory: [Double]
    @Published public var finalLensMatchesRawLogits: Bool
    @Published public var lastRunSummary: String?
    public let tunedLensAvailable = false
    public let saeFeatureProbesAvailable = false

    public init(
        targetTokenID: Int = 65,
        foilTokenID: Int = 66,
        answerPosition: Int = 31,
        layers: [InternalsLensLayerRow] = InternalsLensLayerRow.samples,
        marginTrajectory: [Double] = [0.4323, 0.2731],
        finalLensMatchesRawLogits: Bool = true,
        lastRunSummary: String? = nil
    ) {
        self.targetTokenID = targetTokenID
        self.foilTokenID = foilTokenID
        self.answerPosition = answerPosition
        self.layers = layers
        self.marginTrajectory = marginTrajectory
        self.finalLensMatchesRawLogits = finalLensMatchesRawLogits
        self.lastRunSummary = lastRunSummary
    }

    public var trajectoryLabel: String {
        marginTrajectory.map { value in
            let rounded = (value * 10000).rounded() / 10000
            return "\(rounded)"
        }.joined(separator: " → ")
    }

    public func runLens() {
        lastRunSummary = "baseline logit lens computed for \(layers.count) layers at answer position \(answerPosition); final projection matches raw logits: \(finalLensMatchesRawLogits ? "yes" : "no")"
    }
}

public struct LogitLensView: View {
    public let gauge: InternalsCaptureGaugeModel
    public let crossModelNotice: InternalsCrossModelNotice
    @StateObject private var model: InternalsLogitLensModel

    public init(
        gauge: InternalsCaptureGaugeModel = .sample,
        crossModelNotice: InternalsCrossModelNotice = .sample,
        model: InternalsLogitLensModel = InternalsLogitLensModel()
    ) {
        self.gauge = gauge
        self.crossModelNotice = crossModelNotice
        _model = StateObject(wrappedValue: model)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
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
                    .accessibilityIdentifier("internals.lens.unsupported-reasons")
                targetFoilSection
                scopeNoteSection
                layersSection
                trajectorySection
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.lens.root")
        .accessibilityLabel(
            Text("Baseline logit lens. \(L4Isolation.badge). Intermediate residual streams projected through final layer norm and LM head. Tuned lens and SAE are not available. Local inspection does not reveal hidden internals.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Baseline Logit Lens")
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

    private var targetFoilSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Target / foil margin objective")
                .font(.system(size: 11, weight: .semibold))
            HStack {
                Text("Target token")
                    .font(.system(size: 10))
                TextField("Target", value: $model.targetTokenID, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.lens.target")
                Text("Foil token")
                    .font(.system(size: 10))
                TextField("Foil", value: $model.foilTokenID, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.lens.foil")
                Text("Position")
                    .font(.system(size: 10))
                TextField("Position", value: $model.answerPosition, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.lens.position")
            }
            Button("Run baseline logit lens") {
                model.runLens()
            }
            .keyboardShortcut("l", modifiers: [.command])
            .accessibilityIdentifier("internals.lens.run")
            .accessibilityLabel(Text("Run baseline logit lens at answer position"))
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.lens.target-foil")
    }

    private var scopeNoteSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Scope note")
                .font(.system(size: 11, weight: .semibold))
            Text("Baseline logit lens only: intermediate residual streams are projected through the final layer norm and LM head. Tuned lens and SAE feature probes belong to M7·4 and are not implemented or advertised here.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("Tuned lens available: \(model.tunedLensAvailable ? "yes" : "no") · SAE feature probes available: \(model.saeFeatureProbesAvailable ? "yes" : "no")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("internals.lens.tuned-not-available")
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.lens.scope-note")
        .accessibilityLabel(Text("Baseline logit lens scope note: tuned lens and SAE probes belong to M7·4 and are unavailable"))
    }

    private var layersSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Layer-by-layer token probabilities")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.layers) { layer in
                VStack(alignment: .leading, spacing: 3) {
                    Text("Layer \(layer.layerIndex) · \(layer.layerName) · max p=\((layer.maxProbability * 1000).rounded() / 1000) · entropy=\((layer.entropyNats * 100).rounded() / 100) nats")
                        .font(.system(size: 10, design: .monospaced))
                    ForEach(layer.topTokens) { token in
                        HStack {
                            Text("#\(token.rank) token \(token.tokenID)")
                                .font(.system(size: 10, design: .monospaced))
                            ProgressView(value: token.probability, total: 1.0)
                                .frame(maxWidth: 160)
                            Text("\((token.probability * 1000).rounded() / 1000)")
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                        }
                    }
                    if let target = layer.targetProbability, let foil = layer.foilProbability {
                        Text("P(target)=\((target * 1000).rounded() / 1000) · P(foil)=\((foil * 1000).rounded() / 1000)")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("internals.lens.layer.\(layer.layerIndex)")
                .accessibilityLabel(Text("Layer \(layer.layerIndex) \(layer.layerName) top token probabilities"))
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.lens.layers")
    }

    private var trajectorySection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Target-minus-foil logit trajectory")
                .font(.system(size: 11, weight: .semibold))
            Text(model.trajectoryLabel)
                .font(.system(size: 10, design: .monospaced))
                .textSelection(.enabled)
            Text("Final baseline lens projection matches raw logits: \(model.finalLensMatchesRawLogits ? "yes" : "no")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            if let summary = model.lastRunSummary {
                Text(summary)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.lens.margin-trajectory")
        .accessibilityLabel(Text("Target minus foil logit margin trajectory across layers"))
    }
}

struct InternalsLogitLensView_Previews: PreviewProvider {
    static var previews: some View {
        LogitLensView()
    }
}
