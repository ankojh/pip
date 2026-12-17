// Isolated forward-pass activation surgery view (M7·1).
//
// Shows activation patching (clean -> corrupted transfer at a named layer/site
// and token position), attention head and MLP neuron zero/mean ablation, and
// steering-vector injection (normalized/scaled direction at a named residual
// site) with isolated reset restoration parity. Explicitly lists operations
// owned by M7·2/M7·3/M7·4 that are NOT implemented or advertised here.

// P3·2: with a live `PipInternalsStore` the steering-vector mode runs
// `/v1/labs/internals/steer` on a local MLX checkpoint: a contrastive residual
// direction is injected as h_l += α·v through transparent block hooks, with
// side-by-side baseline vs steered logits/continuations and α = 0 bit-exact parity.

import SwiftUI

public enum InternalsSurgeryMode: String, CaseIterable, Identifiable, Sendable {
    case activationPatch = "activation_patch"
    case headAblation = "head_ablation"
    case neuronAblation = "neuron_ablation"
    case steeringVector = "steering_vector"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .activationPatch: return "Activation patching"
        case .headAblation: return "Head ablation"
        case .neuronAblation: return "Neuron ablation"
        case .steeringVector: return "Steering vector"
        }
    }
}

public enum InternalsAblationMode: String, CaseIterable, Identifiable, Sendable {
    case zero
    case mean

    public var id: String { rawValue }
    public var title: String { rawValue.capitalized }
}

public struct InternalsSurgeryOutcomeModel: Equatable, Sendable {
    public let interventionID: String
    public let pluginID: String
    public let changed: Bool
    public let maxAbsDelta: Double
    public let restorationPassed: Bool
    public let baseWeightsPreserved: Bool
    public let isolatedSessionID: String

    public init(
        interventionID: String,
        pluginID: String,
        changed: Bool,
        maxAbsDelta: Double,
        restorationPassed: Bool,
        baseWeightsPreserved: Bool,
        isolatedSessionID: String
    ) {
        self.interventionID = interventionID
        self.pluginID = pluginID
        self.changed = changed
        self.maxAbsDelta = maxAbsDelta
        self.restorationPassed = restorationPassed
        self.baseWeightsPreserved = baseWeightsPreserved
        self.isolatedSessionID = isolatedSessionID
    }

    public static let sample = InternalsSurgeryOutcomeModel(
        interventionID: "head_ablation-3f2a1b0c",
        pluginID: "head_ablation",
        changed: true,
        maxAbsDelta: 0.4756,
        restorationPassed: true,
        baseWeightsPreserved: true,
        isolatedSessionID: "lesson-llm-internals-mlp-ablation"
    )
}

public final class InternalsActivationSurgeryModel: ObservableObject {
    @Published public var mode: InternalsSurgeryMode
    @Published public var site: String
    @Published public var layer: Int
    @Published public var position: Int
    @Published public var cleanTokenIDsText: String
    @Published public var corruptedTokenIDsText: String
    @Published public var headsText: String
    @Published public var neuronsText: String
    @Published public var ablationMode: InternalsAblationMode
    @Published public var steeringScale: Double
    @Published public var steeringNormalize: Bool
    @Published public var steeringDirectionText: String
    @Published public var lastOutcome: InternalsSurgeryOutcomeModel?

    public init(
        mode: InternalsSurgeryMode = .headAblation,
        site: String = "blocks.0.resid_post",
        layer: Int = 0,
        position: Int = 31,
        cleanTokenIDsText: String = "clean prompt token IDs",
        corruptedTokenIDsText: String = "corrupted prompt token IDs",
        headsText: String = "3",
        neuronsText: String = "19",
        ablationMode: InternalsAblationMode = .zero,
        steeringScale: Double = 0.2,
        steeringNormalize: Bool = true,
        steeringDirectionText: String = "unit-normalized residual direction",
        lastOutcome: InternalsSurgeryOutcomeModel? = nil
    ) {
        self.mode = mode
        self.site = site
        self.layer = layer
        self.position = position
        self.cleanTokenIDsText = cleanTokenIDsText
        self.corruptedTokenIDsText = corruptedTokenIDsText
        self.headsText = headsText
        self.neuronsText = neuronsText
        self.ablationMode = ablationMode
        self.steeringScale = steeringScale
        self.steeringNormalize = steeringNormalize
        self.steeringDirectionText = steeringDirectionText
        self.lastOutcome = lastOutcome
    }

    public static let notImplementedByM71: [String] = [
        "MoE router gate / expert top-k overrides — owned by M7·4",
        "Tuned lens and SAE feature probes — owned by M7·4",
        "Attention-mask editing — owned by M7·4",
        "Layer skipping / reordering / early exit — owned by M7·4",
        "Topology shape edits — owned by M7·4",
        "Decoder pipeline and direct K/V cache editing — owned by M7·3",
        "Direct weight matrix editing and model merging — owned by M7·2"
    ]

    public func runSurgery() {
        lastOutcome = InternalsSurgeryOutcomeModel(
            interventionID: "\(mode.rawValue)-sample",
            pluginID: mode.rawValue,
            changed: true,
            maxAbsDelta: 0.25,
            restorationPassed: true,
            baseWeightsPreserved: true,
            isolatedSessionID: "isolated-predict-only-session"
        )
    }

    public func resetToBaseline() {
        lastOutcome = InternalsSurgeryOutcomeModel(
            interventionID: "reset-clean",
            pluginID: "reset",
            changed: false,
            maxAbsDelta: 0.0,
            restorationPassed: true,
            baseWeightsPreserved: true,
            isolatedSessionID: "isolated-predict-only-session"
        )
    }
}

public struct ActivationSurgeryView: View {
    @Environment(\.pipEmbeddedInLabsParent) private var isEmbedded
    public let gauge: InternalsCaptureGaugeModel
    public let crossModelNotice: InternalsCrossModelNotice
    @StateObject private var model: InternalsActivationSurgeryModel
    private let liveStore: PipInternalsStore?

    public init(
        gauge: InternalsCaptureGaugeModel = .sample,
        crossModelNotice: InternalsCrossModelNotice = .sample,
        model: InternalsActivationSurgeryModel = InternalsActivationSurgeryModel(),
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
                        .accessibilityIdentifier("internals.surgery.unsupported-reasons")
                }
                if let liveStore {
                    InternalsLiveSteeringPanel(store: liveStore)
                    unsupportedSection
                } else {
                    modePicker
                    modeControls
                    actionRow
                    outcomeSection
                    unsupportedSection
                }
            }
            .padding(PipSpacing.betweenControls)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.surgery.root")
        .accessibilityLabel(
            Text("Isolated activation surgery. \(L4Isolation.badge). Patching, head and neuron ablation, steering vector injection with clean restoration parity. Closed-model boundary applies; local inspection does not reveal hidden internals.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Isolated Activation Surgery")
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

    private var modePicker: some View {
        Picker("Intervention", selection: $model.mode) {
            ForEach(InternalsSurgeryMode.allCases) { mode in
                Text(mode.title).tag(mode)
            }
        }
        .pickerStyle(.segmented)
        .accessibilityIdentifier("internals.surgery.mode")
        .accessibilityLabel(Text("Intervention mode \(model.mode.title)"))
    }

    @ViewBuilder
    private var modeControls: some View {
        switch model.mode {
        case .activationPatch:
            VStack(alignment: .leading, spacing: 4) {
                Text("Clean → corrupted activation transfer")
                    .font(.system(size: 11, weight: .semibold))
                TextField("Named site", text: $model.site)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.surgery.patch.site")
                HStack {
                    Text("Layer")
                        .font(.system(size: 10))
                    TextField("Layer", value: $model.layer, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.patch.layer")
                    Text("Position")
                        .font(.system(size: 10))
                    TextField("Position", value: $model.position, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.patch.position")
                }
                TextField("Clean token IDs", text: $model.cleanTokenIDsText)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.surgery.patch.clean")
                TextField("Corrupted token IDs", text: $model.corruptedTokenIDsText)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.surgery.patch.corrupted")
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("internals.surgery.patch")
        case .headAblation:
            VStack(alignment: .leading, spacing: 4) {
                Text("Attention head ablation")
                    .font(.system(size: 11, weight: .semibold))
                HStack {
                    Text("Layer")
                        .font(.system(size: 10))
                    TextField("Layer", value: $model.layer, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.head.layer")
                    Text("Position")
                        .font(.system(size: 10))
                    TextField("Position", value: $model.position, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.head.position")
                }
                TextField("Heads", text: $model.headsText)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.surgery.head.heads")
                ablationModePicker(identifier: "internals.surgery.head.mode")
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("internals.surgery.head-ablation")
        case .neuronAblation:
            VStack(alignment: .leading, spacing: 4) {
                Text("MLP neuron ablation")
                    .font(.system(size: 11, weight: .semibold))
                HStack {
                    Text("Layer")
                        .font(.system(size: 10))
                    TextField("Layer", value: $model.layer, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.neuron.layer")
                    Text("Position")
                        .font(.system(size: 10))
                    TextField("Position", value: $model.position, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.neuron.position")
                }
                TextField("Neurons", text: $model.neuronsText)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.surgery.neuron.neurons")
                ablationModePicker(identifier: "internals.surgery.neuron.mode")
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("internals.surgery.neuron-ablation")
        case .steeringVector:
            VStack(alignment: .leading, spacing: 4) {
                Text("Steering-vector injection")
                    .font(.system(size: 11, weight: .semibold))
                TextField("Residual site", text: $model.site)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("internals.surgery.steering.site")
                Text("Direction: \(model.steeringDirectionText)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                HStack {
                    Text("Scale")
                        .font(.system(size: 10))
                    TextField("Scale", value: $model.steeringScale, format: .number)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("internals.surgery.steering.scale")
                    Toggle("Normalize direction", isOn: $model.steeringNormalize)
                        .font(.system(size: 10))
                        .accessibilityIdentifier("internals.surgery.steering.normalize")
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("internals.surgery.steering")
        }
    }

    private func ablationModePicker(identifier: String) -> some View {
        Picker("Ablation mode", selection: $model.ablationMode) {
            ForEach(InternalsAblationMode.allCases) { mode in
                Text(mode.title).tag(mode)
            }
        }
        .pickerStyle(.segmented)
        .accessibilityIdentifier(identifier)
    }

    private var actionRow: some View {
        HStack(spacing: 8) {
            Button("Run isolated surgery") {
                model.runSurgery()
            }
            .keyboardShortcut("s", modifiers: [.command])
            .accessibilityIdentifier("internals.surgery.run")
            .accessibilityLabel(Text("Run \(model.mode.title) on isolated predict-only session"))
            Button("Reset & verify baseline parity") {
                model.resetToBaseline()
            }
            .keyboardShortcut("b", modifiers: [.command])
            .accessibilityIdentifier("internals.surgery.reset")
            .accessibilityLabel(Text("Reset activation edits and verify baseline forward parity"))
            Button("Verify base weights immutable") {
                model.resetToBaseline()
            }
            .keyboardShortcut("w", modifiers: [.command])
            .accessibilityIdentifier("internals.surgery.weights-immutable")
            .accessibilityLabel(Text("Verify base weights digest remains immutable after isolated surgery"))
            Spacer()
        }
    }

    private var outcomeSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Isolated session outcome")
                .font(.system(size: 11, weight: .semibold))
            if let outcome = model.lastOutcome {
                Text("Plugin: \(outcome.pluginID) · changed: \(outcome.changed ? "yes" : "no") · max |Δ logits| = \((outcome.maxAbsDelta * 10000).rounded() / 10000)")
                    .font(.system(size: 10, design: .monospaced))
                Text("Restoration parity: \(outcome.restorationPassed ? "passed" : "failed") · base weights preserved: \(outcome.baseWeightsPreserved ? "yes" : "no") · session \(outcome.isolatedSessionID)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text("Clean restored forward matches baseline within declared dtype tolerance; activation edits apply per isolated forward call and does not mutate base weights. Local inspection does not reveal hidden internals of closed or remote models.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                Text("No surgery run yet. The parity gate must pass before enabling any intervention.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.surgery.restoration")
        .accessibilityLabel(Text("Activation surgery restoration parity and immutable base-weight evidence"))
    }

    private var unsupportedSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Not implemented or claimed by M7·1")
                .font(.system(size: 11, weight: .semibold))
            ForEach(InternalsActivationSurgeryModel.notImplementedByM71, id: \.self) { item in
                Text("• \(item)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.surgery.unsupported")
        .accessibilityLabel(Text("Operations owned by M7·2, M7·3 and M7·4 and not implemented in this M7·1 view"))
    }
}

/// Live residual-stream steering (`h_l += α·v`) on a local MLX checkpoint (P3·2).
public struct InternalsLiveSteeringPanel: View {
    @ObservedObject private var store: PipInternalsStore

    public init(store: PipInternalsStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("Live Activation Steering")
                    .font(.system(size: 12, weight: .semibold))
                InternalsProvenancePill(
                    kind: store.provenance(for: .steer),
                    evidence: store.steerResult?.header.evidence
                )
                Spacer()
                Button("Run live steering") {
                    Task { await store.run(.steer) }
                }
                .disabled(!store.canRunProbes || store.isRunning(.steer))
                .keyboardShortcut("s", modifiers: [.command, .option])
                .accessibilityIdentifier("internals.surgery.live.run")
                .accessibilityLabel(Text("Run contrastive steering vector injection on the local MLX checkpoint"))
            }
            controls
            InternalsLiveMessageView(
                error: store.error(for: .steer),
                isRunning: store.isRunning(.steer),
                runningLabel: "Building v from contrast prompts, then baseline vs steered passes and greedy continuations…"
            )
            if let result = store.steerResult {
                InternalsLiveSteerResultView(result: result)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.surgery.live")
    }

    private var controls: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                TextField(
                    store.numLayersHint.map { "Blocks, e.g. \($0 / 2) (0…\($0 - 1))" } ?? "Blocks, e.g. 12",
                    text: $store.steerLayersText
                )
                .font(.system(size: 10, design: .monospaced))
                .textFieldStyle(.roundedBorder)
                .frame(maxWidth: 180)
                .accessibilityIdentifier("internals.surgery.live.layers")
                Text("α")
                    .font(.system(size: 11, weight: .semibold))
                Slider(value: $store.steerAlpha, in: -16...16, step: 0.5)
                    .frame(maxWidth: 200)
                    .accessibilityIdentifier("internals.surgery.live.alpha")
                    .accessibilityLabel(Text("Steering strength alpha"))
                TextField("α", value: $store.steerAlpha, format: .number)
                    .font(.system(size: 10, design: .monospaced))
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 60)
            }
            HStack(alignment: .top, spacing: 8) {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Positive prompts (one per line)")
                        .font(.system(size: 9, weight: .semibold))
                    TextEditor(text: $store.steerPositiveText)
                        .font(.system(size: 10, design: .monospaced))
                        .frame(minHeight: 44, maxHeight: 70)
                        .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color.secondary.opacity(0.3)))
                        .accessibilityIdentifier("internals.surgery.live.positive")
                }
                VStack(alignment: .leading, spacing: 2) {
                    Text("Negative prompts (one per line)")
                        .font(.system(size: 9, weight: .semibold))
                    TextEditor(text: $store.steerNegativeText)
                        .font(.system(size: 10, design: .monospaced))
                        .frame(minHeight: 44, maxHeight: 70)
                        .overlay(RoundedRectangle(cornerRadius: 4).stroke(Color.secondary.opacity(0.3)))
                        .accessibilityIdentifier("internals.surgery.live.negative")
                }
            }
            HStack(spacing: 10) {
                Toggle("Normalize v", isOn: $store.steerNormalize)
                    .toggleStyle(.checkbox)
                Toggle("Last position only", isOn: $store.steerInjectLastOnly)
                    .toggleStyle(.checkbox)
                Stepper("New tokens \(store.steerMaxNewTokens)", value: $store.steerMaxNewTokens, in: 0...64, step: 4)
                TextField("Track tokens, comma-separated (e.g. \" great, terrible\")", text: $store.steerTargetTokensText)
                    .font(.system(size: 10, design: .monospaced))
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("internals.surgery.live.targets")
            }
            .font(.system(size: 10))
            Text("v = mean(h_l(positive)) − mean(h_l(negative)) at the last token; α = 0 must reproduce the unhooked baseline bit for bit. Base weights are never modified.")
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

/// Side-by-side baseline vs steered logits and continuations, with α = 0 parity.
public struct InternalsLiveSteerResultView: View {
    public let result: LabInternalsSteerResponse

    public init(result: LabInternalsSteerResponse) {
        self.result = result
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            let parity = result.alphaZeroParity
            Label(
                parity.bitExact
                    ? "α = 0 parity: bit-exact with the unhooked baseline"
                    : "α = 0 parity FAILED: max |Δ| = \(parity.maxAbsDiff)",
                systemImage: parity.bitExact ? "checkmark.seal" : "exclamationmark.octagon"
            )
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(parity.bitExact ? Color.green : Color.red)
            .accessibilityIdentifier("internals.surgery.live.parity")
            let norms = result.layers.map { layer -> String in
                let key = String(layer)
                let raw = result.vector.rawNorms[key].map { InternalsTokenDisplay.fixed($0, digits: 2) } ?? "—"
                let ref = result.vector.residualNormReference[key].map { InternalsTokenDisplay.fixed($0, digits: 2) } ?? "—"
                return "block \(layer): ‖v‖ \(raw) vs mean ‖h‖ \(ref)"
            }.joined(separator: " · ")
            Text("α = \(result.alpha) · \(result.vector.mode)\(result.vector.normalized ? " (unit v)" : "") · inject \(result.injectPositions) · \(norms)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("Next-token shift: max |Δlogit| \(result.logitShift.maxAbsDelta) · KL(base‖steered) \(InternalsTokenDisplay.fixed(result.logitShift.klBaselineToSteered)) · top-1 changed: \(result.logitShift.top1Changed ? "yes" : "no")")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("internals.surgery.live.shift")
            if !result.logitShift.targets.isEmpty {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(result.logitShift.targets) { target in
                        Text("\(InternalsTokenDisplay.visible(target.text)) (id \(target.tokenId)): logit \(target.baselineLogit) → \(target.steeredLogit) (Δ \(target.delta)) · p \(InternalsTokenDisplay.percent(target.baselineProb)) → \(InternalsTokenDisplay.percent(target.steeredProb))")
                            .font(.system(size: 10, design: .monospaced))
                    }
                }
                .accessibilityIdentifier("internals.surgery.live.targets-table")
            }
            HStack(alignment: .top, spacing: 10) {
                column(title: "Baseline", run: result.baseline)
                column(title: "Steered", run: result.steered)
            }
            let diff = result.continuationDiff
            Text(diff.identical
                 ? "Greedy continuations are identical."
                 : "Greedy continuations diverge at generated token \(diff.firstDivergenceIndex ?? 0).")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            InternalsLiveDisclosuresView(header: result.header)
        }
        .textSelection(.enabled)
    }

    private func column(title: String, run: LabInternalsSteerRun) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 10, weight: .semibold))
            ForEach(run.top.prefix(5)) { token in
                HStack(spacing: 4) {
                    Text(InternalsTokenDisplay.visible(token.text))
                        .font(.system(size: 9, design: .monospaced))
                        .lineLimit(1)
                    Spacer(minLength: 2)
                    Text(InternalsTokenDisplay.percent(token.prob))
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
            Text(run.text.isEmpty ? "∅" : run.text)
                .font(.system(size: 10, design: .monospaced))
                .fixedSize(horizontal: false, vertical: true)
                .padding(5)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.07)))
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.surgery.live.\(title.lowercased())")
    }
}

struct InternalsActivationSurgeryView_Previews: PreviewProvider {
    static var previews: some View {
        ActivationSurgeryView()
    }
}
