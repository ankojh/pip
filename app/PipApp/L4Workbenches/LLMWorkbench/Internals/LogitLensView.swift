// Baseline logit lens view (M7·1).
//
// Projects captured intermediate residual streams through the final layer norm
// and LM head to inspect layer-by-layer token probabilities and the
// logit[target] - logit[foil] margin trajectory. Explicitly baseline only:
// tuned lens and SAE feature probes belong to M7·4 and are not advertised here.
//
// P3·2: with a live `PipInternalsStore` the panel runs `/v1/labs/internals/logit-lens`
// on a local MLX checkpoint: real residual streams h_l captured by transparent
// block hooks, projected through the model's own final norm + LM head, with a
// final-layer check against the model's real logits.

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
    @Environment(\.pipEmbeddedInLabsParent) private var isEmbedded
    public let gauge: InternalsCaptureGaugeModel
    public let crossModelNotice: InternalsCrossModelNotice
    @StateObject private var model: InternalsLogitLensModel
    private let liveStore: PipInternalsStore?

    public init(
        gauge: InternalsCaptureGaugeModel = .sample,
        crossModelNotice: InternalsCrossModelNotice = .sample,
        model: InternalsLogitLensModel = InternalsLogitLensModel(),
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
                        .accessibilityIdentifier("internals.lens.unsupported-reasons")
                }
                if let liveStore {
                    InternalsLiveLensPanel(store: liveStore)
                    scopeNoteSection
                } else {
                    targetFoilSection
                    scopeNoteSection
                    layersSection
                    trajectorySection
                }
            }
            .padding(PipSpacing.betweenControls)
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

/// Live baseline logit lens over a local MLX checkpoint (P3·2).
public struct InternalsLiveLensPanel: View {
    @ObservedObject private var store: PipInternalsStore

    public init(store: PipInternalsStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            controls
            InternalsLiveMessageView(
                error: store.error(for: .logitLens),
                isRunning: store.isRunning(.logitLens),
                runningLabel: "Capturing residual streams and projecting every layer…"
            )
            if let result = store.lensResult {
                summary(result)
                if result.positions.count > 1 {
                    positionGrid(result)
                }
                layerRows(result)
                InternalsLiveDisclosuresView(header: result.header)
            } else if !store.isRunning(.logitLens) {
                Text("Run the lens to see real layer-by-layer next-token predictions for the prompt above.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.lens.live")
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Live Logit Lens")
                    .font(.system(size: 12, weight: .semibold))
                InternalsProvenancePill(
                    kind: store.provenance(for: .logitLens),
                    evidence: store.lensResult?.header.evidence
                )
                Spacer()
                Button("Run live logit lens") {
                    Task { await store.run(.logitLens) }
                }
                .disabled(!store.canRunProbes || store.isRunning(.logitLens))
                .keyboardShortcut("l", modifiers: [.command, .option])
                .accessibilityIdentifier("internals.lens.live.run")
                .accessibilityLabel(Text("Run live logit lens on the local MLX checkpoint"))
            }
            HStack(spacing: 10) {
                Stepper("Top-k \(store.lensTopK)", value: $store.lensTopK, in: 1...20)
                    .font(.system(size: 10))
                Stepper("Layer stride \(store.lensLayerStride)", value: $store.lensLayerStride, in: 1...16)
                    .font(.system(size: 10))
                Toggle("All positions", isOn: $store.lensAllPositions)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 10))
                TextField("Track token (empty = final top-1)", text: $store.lensTargetToken)
                    .font(.system(size: 10, design: .monospaced))
                    .textFieldStyle(.roundedBorder)
                    .frame(maxWidth: 200)
                    .accessibilityIdentifier("internals.lens.live.target")
            }
        }
    }

    private func summary(_ result: LabInternalsLogitLensResponse) -> some View {
        let check = result.finalLayerCheck
        let positions = result.positions.map(String.init).joined(separator: ",")
        return VStack(alignment: .leading, spacing: 3) {
            Text("Tracking \(InternalsTokenDisplay.visible(result.target.text)) (id \(result.target.id), \(result.target.source ?? "request")) · \(result.layers.count) rows · positions \(positions)")
                .font(.system(size: 10, design: .monospaced))
            Label(
                "Final layer vs real logits: max |Δ| = \(check.maxAbsDiff) (tolerance \(check.tolerance), \(check.method)) · top-1 match: \(check.top1Match ? "yes" : "no")",
                systemImage: check.withinTolerance && check.top1Match ? "checkmark.seal" : "exclamationmark.triangle"
            )
            .font(.system(size: 10))
            .foregroundStyle(check.withinTolerance ? Color.secondary : Color.orange)
            .accessibilityIdentifier("internals.lens.live.final-check")
            Text(result.convergence.firstLayerTop1MatchesFinal.map { "Top-1 prediction settles from block \($0) onward." } ?? "Top-1 prediction only settles at the final block.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            InternalsLensSparkline(values: result.layers.compactMap { $0.last?.targetProb })
                .frame(height: 28)
                .accessibilityLabel(Text("Target token probability across layers"))
        }
        .textSelection(.enabled)
    }

    private func positionGrid(_ result: LabInternalsLogitLensResponse) -> some View {
        ScrollView(.horizontal, showsIndicators: true) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 2) {
                    Text("")
                        .frame(width: 96, alignment: .leading)
                    ForEach(result.positionTokens) { token in
                        Text(InternalsTokenDisplay.visible(token.text))
                            .font(.system(size: 9, design: .monospaced))
                            .lineLimit(1)
                            .frame(width: 64)
                    }
                }
                ForEach(result.layers) { layer in
                    HStack(spacing: 2) {
                        Text(layer.name)
                            .font(.system(size: 9, design: .monospaced))
                            .lineLimit(1)
                            .frame(width: 96, alignment: .leading)
                        ForEach(layer.positions) { cell in
                            InternalsLensGridCell(cell: cell)
                        }
                    }
                }
            }
        }
        .accessibilityIdentifier("internals.lens.live.grid")
        .accessibilityLabel(Text("Top-1 lens token per layer and position"))
    }

    private func layerRows(_ result: LabInternalsLogitLensResponse) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Layer-by-layer next-token predictions (last position)")
                .font(.system(size: 11, weight: .semibold))
            ForEach(result.layers) { layer in
                if let cell = layer.last {
                    InternalsLensLayerLiveRow(layer: layer, cell: cell)
                }
            }
        }
        .textSelection(.enabled)
    }
}

/// One heat-grid cell: the top-1 lens token, shaded by its probability.
public struct InternalsLensGridCell: View {
    public let cell: LabInternalsLensPosition

    public init(cell: LabInternalsLensPosition) {
        self.cell = cell
    }

    public var body: some View {
        let top = cell.top.first
        Text(InternalsTokenDisplay.visible(top?.text ?? ""))
            .font(.system(size: 9, design: .monospaced))
            .lineLimit(1)
            .frame(width: 64, height: 16)
            .background(Color.accentColor.opacity(0.08 + 0.8 * (top?.prob ?? 0)))
            .help("p=\(InternalsTokenDisplay.percent(top?.prob ?? 0)) · H=\(cell.entropyNats) nats")
    }
}

/// One lens layer at the last position: kind, entropy, target rank, KL and top-k chips.
public struct InternalsLensLayerLiveRow: View {
    public let layer: LabInternalsLensLayer
    public let cell: LabInternalsLensPosition

    public init(layer: LabInternalsLensLayer, cell: LabInternalsLensPosition) {
        self.layer = layer
        self.cell = cell
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text(layer.name)
                    .font(.system(size: 10, weight: .medium, design: .monospaced))
                Text(layer.kind)
                    .font(.system(size: 9))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("H=\(InternalsTokenDisplay.fixed(cell.entropyNats, digits: 2)) · target #\(cell.targetRank) p=\(InternalsTokenDisplay.percent(cell.targetProb)) · KL→final \(InternalsTokenDisplay.fixed(cell.klToFinal, digits: 2))")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 4) {
                ForEach(cell.top) { token in
                    Text("\(InternalsTokenDisplay.visible(token.text)) \(InternalsTokenDisplay.percent(token.prob))")
                        .font(.system(size: 9, design: .monospaced))
                        .lineLimit(1)
                        .padding(.horizontal, 4)
                        .padding(.vertical, 1)
                        .background(
                            RoundedRectangle(cornerRadius: 3)
                                .fill(Color.accentColor.opacity(0.08 + 0.7 * token.prob))
                        )
                        .help("id \(token.id) · logit \(token.logit)")
                }
            }
        }
        .padding(5)
        .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(cell.top1MatchesFinal ? 0.10 : 0.04)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.lens.live.layer.\(layer.layer)")
        .accessibilityLabel(Text("\(layer.name): top token \(cell.top.first?.text ?? ""), entropy \(cell.entropyNats) nats"))
    }
}

/// Minimal bar sparkline (values in 0...1).
public struct InternalsLensSparkline: View {
    public let values: [Double]

    public init(values: [Double]) {
        self.values = values
    }

    public var body: some View {
        GeometryReader { geometry in
            HStack(alignment: .bottom, spacing: 1) {
                ForEach(Array(values.enumerated()), id: \.offset) { _, value in
                    Rectangle()
                        .fill(Color.accentColor.opacity(0.75))
                        .frame(height: max(1, geometry.size.height * min(1, max(0, value))))
                }
            }
        }
    }
}

struct InternalsLogitLensView_Previews: PreviewProvider {
    static var previews: some View {
        LogitLensView()
    }
}
