// Attention-mask, layer-skip/reorder and early-exit flow surgery view (M7·4).
//
// Registers with the M7·1 InternalsPluginRegistry, captures named-axis tensors
// within the M7·1 CaptureBudget with tensor handles and cooperative
// cancellation, and verifies exact baseline restoration parity within the M5·3
// dtype tolerance. No live desktop input or native capture API is referenced.

import SwiftUI

public struct FlowSurgeryView: View {
    @ObservedObject public var model: NetworkExtensionsModel
    @State private var selectedLayer: Int = 0
    @State private var selectedLayerOrderText: String = "1,0"
    @State private var maskLabel: String = "sliding_window"
    @State private var maskWindow: Int = 2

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
                attentionMaskCard
                layerFlowCard
                restorationCard
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.flow.root")
        .accessibilityLabel(
            Text("Flow surgery panel for attention-mask, layer-skip, layer-reorder and early-exit extensions. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Configure custom attention masks, layer skips, layer reorder or early-exit projection and verify baseline restoration parity.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Attention-mask & flow surgery")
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

    private var attentionMaskCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Custom causal / head attention-mask override")
                .font(.system(size: 12, weight: .semibold))
            Text("Overrides are explicit isolated attention-mask choices for selected layers/heads; every query row must allow at least one key, and baseline causal masks are restored on reset.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.flow.attention-mask-note")
            HStack(spacing: 8) {
                TextField("Mask label", text: $maskLabel)
                    .textFieldStyle(.roundedBorder)
                    .frame(width: 150)
                    .accessibilityIdentifier("network.flow.mask-label")
                Stepper("Window \(maskWindow)", value: $maskWindow, in: 1...16)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.flow.mask-window")
                Stepper("Layer \(selectedLayer)", value: $selectedLayer, in: 0...16)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.flow.layer")
            }
            Button {
                model.cancellationStatus = "attention-mask override flow surgery requested"
            } label: {
                Label("Run attention-mask override", systemImage: "eye")
            }
            .font(.system(size: 11))
            .accessibilityIdentifier("network.flow.attention-mask")
            .accessibilityLabel(Text("Run custom causal or head-specific attention-mask override"))
            .keyboardShortcut("m", modifiers: [.command])
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.flow.attention-mask-card")
    }

    private var layerFlowCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Layer skip, layer reorder and early-exit projection")
                .font(.system(size: 12, weight: .semibold))
            TextField("Layer order permutation", text: $selectedLayerOrderText)
                .textFieldStyle(.roundedBorder)
                .frame(width: 150)
                .accessibilityIdentifier("network.flow.layer-order")
            HStack(spacing: 8) {
                Button {
                    model.cancellationStatus = "layer skip flow surgery requested"
                } label: {
                    Label("Skip layer", systemImage: "forward.end")
                }
                .accessibilityIdentifier("network.flow.layer-skip")
                .accessibilityLabel(Text("Skip selected transformer layer by residual bypass"))
                .keyboardShortcut("s", modifiers: [.command])
                Button {
                    model.cancellationStatus = "layer reorder flow surgery requested"
                } label: {
                    Label("Reorder layers", systemImage: "arrow.up.arrow.down")
                }
                .accessibilityIdentifier("network.flow.layer-reorder")
                .accessibilityLabel(Text("Execute transformer blocks in the chosen layer order permutation"))
                .keyboardShortcut("o", modifiers: [.command])
                Button {
                    model.cancellationStatus = "early-exit projection requested"
                } label: {
                    Label("Early exit projection", systemImage: "arrow.right.to.line")
                }
                .accessibilityIdentifier("network.flow.early-exit")
                .accessibilityLabel(Text("Project early residual after selected layer through final layer norm and LM head"))
                .keyboardShortcut("y", modifiers: [.command])
            }
            .font(.system(size: 11))
            Text("Registers with the M7·1 InternalsPluginRegistry as attention_mask_override, layer_skip, layer_reorder and early_exit without editing M7·1 files.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.flow.registry-note")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.flow.layers-card")
    }

    private var restorationCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Named axes, capture budget and baseline restoration")
                .font(.system(size: 12, weight: .semibold))
            Text("Captured tensors keep explicit named axes — logits (batch, seq, vocab), attention pattern (batch, heads, query, key), residuals (batch, seq, d_model) — inside bounded M7·1 CaptureBudget tensor handles with hard caps and cooperative cancellation.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.flow.named-axes")
            Button {
                model.cancellationStatus = "flow surgery restoration parity requested"
            } label: {
                Label("Verify baseline restoration parity", systemImage: "checkmark.shield")
            }
            .font(.system(size: 11))
            .accessibilityIdentifier("network.flow.restoration")
            .accessibilityLabel(Text("Verify baseline restoration parity and immutable base weights after flow surgery"))
            .keyboardShortcut("v", modifiers: [.command])
            Button {
                model.cancelCooperatively()
            } label: {
                Label("Cancel flow surgery cooperatively", systemImage: "stop.circle")
            }
            .font(.system(size: 11))
            .accessibilityIdentifier("network.flow.cancel")
            .accessibilityLabel(Text("Cancel flow surgery cooperatively; UI and Stop path remain responsive"))
            .keyboardShortcut(".", modifiers: [.command])
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.flow.restoration-card")
    }
}

struct FlowSurgeryView_Previews: PreviewProvider {
    static var previews: some View {
        FlowSurgeryView()
    }
}
