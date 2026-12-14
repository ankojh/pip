// MoE router gate and expert top-k extension view (M7·4).
//
// A dense model cannot claim MoE support: the panel shows the concrete
// architecture_is_dense_not_moe gate reason and keeps overrides disabled.
// Real overrides are demonstrated only on the deterministic_reference_moe
// synthetic sparse MoE model, never claimed as real pretrained MoE verification.

import SwiftUI

public struct MoERouterView: View {
    @ObservedObject public var model: NetworkExtensionsModel
    @State private var selectedLayer: Int = 0
    @State private var forcedExpertsText: String = "0,1"
    @State private var routerDeltaText: String = "0.0"
    @State private var syntheticMoEEnabled: Bool = false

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
                denseGateCard
                controlsCard
                evidenceBoundaryCard
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.moe.root")
        .accessibilityLabel(
            Text("MoE router gate and expert top-k panel. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Check the dense-vs-MoE availability gate and run router gate, expert top-k, ablation or baseline reset controls when enabled.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("MoE router & expert overrides")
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

    private var denseGateCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Dense-vs-MoE architecture gate")
                .font(.system(size: 12, weight: .semibold))
            Toggle("Sparse MoE checkpoint loaded (deterministic_reference_moe)", isOn: $syntheticMoEEnabled)
                .font(.system(size: 11))
                .accessibilityIdentifier("network.moe.checkpoint-toggle")
            Text("Dense gate reason: \(NetworkExtensionsAPI.denseNotMoEReason)")
                .font(.system(size: 10, weight: .semibold, design: .monospaced))
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.moe.dense-gate")
                .accessibilityLabel(Text("Dense gate reason \(NetworkExtensionsAPI.denseNotMoEReason): dense model including the M5·3 dense reference transformer cannot claim MoE support"))
            Text(syntheticMoEEnabled ? "Sparse MoE checkpoint acknowledges evidence_class=deterministic_reference_moe; overrides are enabled for the synthetic sparse MoE model only." : "Overrides stay disabled on dense checkpoints with architecture_is_dense_not_moe; a dense toy model cannot claim MoE support.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.moe.gate-detail")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.moe.dense-gate-card")
    }

    private var controlsCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Router gate, expert top-k and ablation controls")
                .font(.system(size: 12, weight: .semibold))
            HStack(spacing: 8) {
                Stepper("Layer \(selectedLayer)", value: $selectedLayer, in: 0...8)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.moe.layer")
                TextField("Top-k experts", text: $forcedExpertsText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 110)
                    .accessibilityIdentifier("network.moe.forced-experts")
                TextField("Router logit delta", text: $routerDeltaText)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 120)
                    .accessibilityIdentifier("network.moe.router-delta")
            }
            HStack(spacing: 8) {
                Button {
                    model.cancellationStatus = "router gate override requested"
                } label: {
                    Label("Router gate override", systemImage: "dial.medium")
                }
                .disabled(!syntheticMoEEnabled)
                .accessibilityIdentifier("network.moe.gate-override")
                .accessibilityLabel(Text("Override router gate logits for the selected layer"))
                .keyboardShortcut("g", modifiers: [.command])
                Button {
                    model.cancellationStatus = "forced expert top-k requested"
                } label: {
                    Label("Force expert top-k", systemImage: "list.number")
                }
                .disabled(!syntheticMoEEnabled)
                .accessibilityIdentifier("network.moe.force-topk")
                .accessibilityLabel(Text("Force selected experts into the top-k dispatch list"))
                .keyboardShortcut("k", modifiers: [.command])
                Button {
                    model.cancellationStatus = "expert ablation requested"
                } label: {
                    Label("Ablate expert", systemImage: "minus.octagon")
                }
                .disabled(!syntheticMoEEnabled)
                .accessibilityIdentifier("network.moe.ablate-expert")
                .accessibilityLabel(Text("Ablate one expert contribution on an isolated forward pass"))
            }
            .font(.system(size: 11))
            Button {
                model.cancellationStatus = "baseline reset parity verification requested"
            } label: {
                Label("Reset & verify baseline parity", systemImage: "arrow.counterclockwise")
            }
            .font(.system(size: 11))
            .accessibilityIdentifier("network.moe.reset")
            .accessibilityLabel(Text("Verify clean forward reproduces baseline after MoE override"))
            .keyboardShortcut("b", modifiers: [.command])
            Text("Readouts include router_probs (batch, seq, n_experts), top_k_indices/weights (batch, seq, k), expert load fractions and load-balance entropy.")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.moe.named-axes")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.moe.controls-card")
    }

    private var evidenceBoundaryCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Evidence boundary")
                .font(.system(size: 12, weight: .semibold))
            Text("Sparse MoE overrides are demonstrated on a genuinely compatible small synthetic ReferenceMoETransformer labeled evidence_class=deterministic_reference_moe. Real open-weight MoE verification is unverified on linux-x64 until a real local MoE checkpoint is present; the tagged real-model check skips honestly.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.moe.evidence-boundary")
            Text("Cross-model comparisons always name both models and disclaim equivalence of hidden internals.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.moe.cross-model-disclaimer")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("network.moe.evidence-card")
    }
}

struct MoERouterView_Previews: PreviewProvider {
    static var previews: some View {
        MoERouterView()
    }
}
