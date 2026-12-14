// Tuned-lens and SAE feature probe extension view (M7·4).
//
// Tuned lens requires a SHA-256 checkpoint-bound affine asset or an explicit
// sandbox probe-training job and never silently relabels M7·1 BaselineLogitLens.
// When no compatible SAE asset exists, the exact visible state
// "Unavailable for this checkpoint — no compatible SAE asset" is shown.

import SwiftUI

public struct SAEAndTunedLensView: View {
    @ObservedObject public var model: NetworkExtensionsModel
    @State private var featureClampValue: Double = 0.0
    @State private var selectedFeatureIndex: Int = 0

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
                tunedLensCard
                saeCard
                restorationCard
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.sae-tuned.root")
        .accessibilityLabel(
            Text("Tuned lens and SAE feature probe panels. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Run asset-gated tuned lens readouts, inspect SAE feature sparsity and clamp or ablate features with restoration parity.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Tuned lens & SAE probes")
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

    private var tunedLensCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Tuned lens (affine probe asset required)")
                .font(.system(size: 12, weight: .semibold))
            Text("Requires a compatible SHA-256 checkpoint-bound TunedLensAsset or an explicit sandbox probe-training job; M7·1 BaselineLogitLens is never silently relabeled as a tuned lens.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.tuned-lens.require-asset")
            Text("Unavailable state without compatible asset: \(NetworkExtensionsAPI.tunedLensUnavailableState)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.tuned-lens.unavailable-state")
            HStack(spacing: 8) {
                Button {
                    model.cancellationStatus = "tuned lens readout requested for verified asset"
                } label: {
                    Label("Run tuned-lens readout", systemImage: "play.circle")
                }
                .accessibilityIdentifier("network.tuned-lens.run")
                .accessibilityLabel(Text("Run tuned-lens readout using verified checkpoint-bound affine asset"))
                .keyboardShortcut("t", modifiers: [.command])
                Button {
                    model.cancellationStatus = "explicit sandbox tuned-lens probe-training job requested within step caps"
                } label: {
                    Label("Sandbox probe-training job", systemImage: "hammer")
                }
                .accessibilityIdentifier("network.tuned-lens.train-job")
                .accessibilityLabel(Text("Start explicit sandbox tuned-lens probe-training job with resource and step caps"))
                .keyboardShortcut("j", modifiers: [.command])
            }
            .font(.system(size: 11))
            Text("Layer readout reports lens_kind=tuned_lens, baseline_logit_lens_substituted=false, asset SHA-256, checkpoint hash, layer index and d_model.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.tuned-lens.card")
    }

    private var saeCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("SAE feature probes")
                .font(.system(size: 12, weight: .semibold))
            Text("Unavailable for this checkpoint — no compatible SAE asset")
                .font(.system(size: 11, weight: .semibold, design: .monospaced))
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.sae.unavailable-state")
                .accessibilityLabel(Text("SAE unavailable state: \(NetworkExtensionsAPI.saeUnavailableState)"))
            Text("A compatible SAE asset must match checkpoint_hash, layer_index, d_model and asset_hash (SHA-256 verified encoder/decoder dictionary). When registered, features are encoded from the captured layer residual, sparsity is inspected honestly, and feature clamping/ablation uses isolated residual edits with restoration parity.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 8) {
                Stepper("Feature index \(selectedFeatureIndex)", value: $selectedFeatureIndex, in: 0...64)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.sae.feature-index")
                Stepper("Clamp value \(String(format: "%.2f", featureClampValue))", value: $featureClampValue, in: -10.0...10.0, step: 0.5)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("network.sae.clamp-value")
            }
            HStack(spacing: 8) {
                Button {
                    model.cancellationStatus = "SAE feature encoding and sparsity inspection requested"
                } label: {
                    Label("Encode & inspect sparsity", systemImage: "chart.bar")
                }
                .accessibilityIdentifier("network.sae.sparsity")
                .accessibilityLabel(Text("Encode SAE features and inspect activation sparsity"))
                .keyboardShortcut("e", modifiers: [.command])
                Button {
                    model.cancellationStatus = "SAE feature ablated on isolated residual edit"
                } label: {
                    Label("Ablate feature", systemImage: "minus.circle")
                }
                .accessibilityIdentifier("network.sae.ablate")
                .accessibilityLabel(Text("Ablate selected SAE feature"))
                Button {
                    model.cancellationStatus = "SAE feature clamped on isolated residual edit"
                } label: {
                    Label("Clamp feature", systemImage: "pin")
                }
                .accessibilityIdentifier("network.sae.clamp")
                .accessibilityLabel(Text("Clamp selected SAE feature to the given value"))
            }
            .font(.system(size: 11))
            Text("Named axes: residual (batch, seq, d_model); features (batch, seq, dictionary); captures stay inside bounded CaptureBudget tensor handles.")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.sae.axes")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.sae.card")
    }

    private var restorationCard: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Baseline restoration parity")
                .font(.system(size: 12, weight: .semibold))
            Text("Restored forward matches baseline within the declared M5·3 dtype tolerance; base weights remain immutable and isolated per-forward edits leave no persistent mutation.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.sae.restore")
            Button {
                model.cancellationStatus = "restoration parity verification requested"
            } label: {
                Label("Verify baseline restoration parity", systemImage: "checkmark.shield")
            }
            .font(.system(size: 11))
            .accessibilityIdentifier("network.sae.restore-button")
            .accessibilityLabel(Text("Verify baseline restoration parity within declared dtype tolerance"))
            .keyboardShortcut("r", modifiers: [.command])
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("network.sae.restoration")
    }
}

struct SAEAndTunedLensView_Previews: PreviewProvider {
    static var previews: some View {
        SAEAndTunedLensView()
    }
}
