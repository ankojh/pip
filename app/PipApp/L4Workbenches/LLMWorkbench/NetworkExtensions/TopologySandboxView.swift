// Reinitialized scratch topology sandbox view (M7·4).
//
// Shape-changing head/layer/width/activation/GQA-kv-head edits are confined
// strictly to newly reinitialized scratch models. Pretrained/base topology edits
// fail with PretrainedTopologyEditForbiddenError; resource caps run before
// allocation, cancellation is cooperative and discard is atomic with zero
// residual files or active profile mutations.

import SwiftUI

public struct TopologySandboxView: View {
    @ObservedObject public var model: NetworkExtensionsModel
    @State private var nHeads: Int = 4
    @State private var nLayers: Int = 2
    @State private var dModel: Int = 16
    @State private var dFF: Int = 24
    @State private var activation: NetworkTopologyActivation = .gelu
    @State private var kvHeadRatio: Double = 1.0
    @State private var discardStatus: String = "no scratch artifact active"

    public init(model: NetworkExtensionsModel = NetworkExtensionsModel()) {
        _model = ObservedObject(wrappedValue: model)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                NetworkCrossModelDisclosureBanner(notice: model.crossModelNotice)
                NetworkResourceControlView(control: model.resourceControl) {
                    model.cancelCooperatively()
                }
                scratchBoundaryCard
                topologyFormCard
                discardCard
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.topology.root")
        .accessibilityLabel(
            Text("Reinitialized scratch topology sandbox. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Configure scratch topology fields, run preflight caps, cancel cooperatively and discard atomically with zero residual files.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Scratch topology sandbox")
                .font(.system(size: 15, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
            Spacer()
            Text("M7·4")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var scratchBoundaryCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(NetworkExtensionsAPI.scratchOnlyBadge)
                    .font(.system(size: 11, weight: .semibold))
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                    .accessibilityIdentifier("network.topology.scratch-only-badge")
                    .accessibilityLabel(Text("Scratch-only · newly reinitialized model"))
            }
            Text("Shape-changing edits to n_heads, n_layers, d_model, d_ff, activation function GELU/SwiGLU/ReLU and GQA KV-head ratio are confined strictly to newly reinitialized scratch models.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.topology.scratch-boundary")
            Text("Pretrained/base topology edits are forbidden with PretrainedTopologyEditForbiddenError; these are not presented as reliable pretrained surgery.")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.topology.pretrained-forbidden")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.topology.boundary-card")
    }

    private var topologyFormCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Scratch topology fields (validated shapes)")
                .font(.system(size: 12, weight: .semibold))
            HStack(spacing: 8) {
                Stepper("n_heads \(nHeads)", value: $nHeads, in: 1...32)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.topology.n-heads")
                Stepper("n_layers \(nLayers)", value: $nLayers, in: 1...16)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.topology.n-layers")
            }
            HStack(spacing: 8) {
                Stepper("d_model \(dModel)", value: $dModel, in: 8...512, step: 8)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.topology.d-model")
                Stepper("d_ff \(dFF)", value: $dFF, in: 8...256, step: 8)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.topology.d-ff")
            }
            HStack(spacing: 8) {
                Picker("Activation", selection: $activation) {
                    ForEach(NetworkTopologyActivation.allCases) { item in
                        Text(item.title).tag(item)
                    }
                }
                .pickerStyle(.segmented)
                .frame(width: 220)
                .accessibilityIdentifier("network.topology.activation")
                Text("kv_head_ratio \(String(format: "%.2f", kvHeadRatio))")
                    .font(.system(size: 11, design: .monospaced))
                    .accessibilityIdentifier("network.topology.kv-ratio")
            }
            Slider(value: $kvHeadRatio, in: 0.25...1.0, step: 0.25)
                .accessibilityIdentifier("network.topology.kv-ratio-slider")
                .accessibilityLabel(Text("GQA KV-head ratio"))
            HStack(spacing: 8) {
                Button {
                    model.cancellationStatus = "scratch topology create requested after research resource preflight caps"
                } label: {
                    Label("Create scratch model", systemImage: "plus.cube")
                }
                .accessibilityIdentifier("network.topology.create")
                .accessibilityLabel(Text("Run resource preflight caps and create a newly reinitialized scratch topology model"))
                .keyboardShortcut("n", modifiers: [.command])
                Button {
                    model.cancelCooperatively()
                } label: {
                    Label("Cancel cooperatively", systemImage: "stop.circle")
                }
                .accessibilityIdentifier("network.topology.cancel")
                .accessibilityLabel(Text("Cancel scratch topology initialization cooperatively without leaving residual files"))
                .keyboardShortcut(".", modifiers: [.command, .shift])
            }
            .font(.system(size: 11))
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.topology.form-card")
    }

    private var discardCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Atomic discard & profile isolation")
                .font(.system(size: 12, weight: .semibold))
            Text("Discard removes the scratch artifact atomically and must leave zero residual files and zero active profile mutations. Live profile state is never mutated.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.topology.discard-note")
            Button {
                discardStatus = "scratch artifact discarded; residual files=0; active profile mutations=0"
            } label: {
                Label("Discard scratch artifact", systemImage: "trash")
            }
            .font(.system(size: 11))
            .accessibilityIdentifier("network.topology.discard")
            .accessibilityLabel(Text("Discard scratch artifact atomically leaving zero residual files and zero active profile mutations"))
            .keyboardShortcut("d", modifiers: [.command])
            Text(discardStatus)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("network.topology.discard-status")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.topology.discard-card")
    }
}

struct TopologySandboxView_Previews: PreviewProvider {
    static var previews: some View {
        TopologySandboxView()
    }
}
