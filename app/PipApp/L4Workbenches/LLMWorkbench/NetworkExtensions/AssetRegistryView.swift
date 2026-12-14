// Per-checkpoint compatibility and asset registry view (M7·4).
//
// Surfaces required architecture, checkpoint-bound asset requirements
// (checkpoint_hash, layer_index, d_model, asset_hash), version, license,
// provenance, demonstrated operation and exact unavailable reasons. No native
// capture, actuator, permission or inter-process module is referenced.

import SwiftUI

public struct AssetRegistryView: View {
    @ObservedObject public var model: NetworkExtensionsModel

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
                Text("Checked checkpoint: \(model.checkedCheckpointLabel)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("network.registry.checkpoint")
                Text("Compatibility is scoped per exact checkpoint. Missing, wrong-layer, wrong-d_model or SHA-256-tampered assets fail closed with AssetCompatibilityError instead of silently substituting a baseline probe.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("network.registry.compatibility-note")
                ForEach(model.entries) { entry in
                    entryCard(entry)
                }
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.registry.root")
        .accessibilityLabel(
            Text("Per-checkpoint extension compatibility and asset registry. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Review required architecture, assets, version, license, provenance, demonstrated operation and unavailable reasons.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Per-checkpoint asset registry")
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

    private func entryCard(_ entry: NetworkExtensionEntrySummary) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(entry.title)
                    .font(.system(size: 12, weight: .semibold))
                Text(entry.available ? "Available" : "Disabled")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(entry.available ? Color.green : Color.orange)
            }
            Text("extension_id: \(entry.extensionID) · kind: \(entry.kind.rawValue) · version: \(entry.version) · license: \(entry.license)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("required_architecture: \(entry.requiredArchitecture)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("required_assets: \(entry.requiredAssets.isEmpty ? "none" : entry.requiredAssets.joined(separator: ", "))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("provenance: \(entry.provenance)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("demonstrated_operation: \(entry.demonstratedOperation)")
                .font(.system(size: 10))
                .fixedSize(horizontal: false, vertical: true)
            Text(entry.available ? "reason: compatible architecture and verified assets" : "unavailable reason: \(entry.reason)")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(entry.available ? Color.secondary : Color.orange)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.registry.reason.\(entry.extensionID)")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("network.registry.entry.\(entry.extensionID)")
        .accessibilityLabel(
            Text("\(entry.title), \(entry.available ? "available" : "unavailable: \(entry.reason)"), required architecture \(entry.requiredArchitecture), version \(entry.version), license \(entry.license).")
        )
    }
}

struct AssetRegistryView_Previews: PreviewProvider {
    static var previews: some View {
        AssetRegistryView()
    }
}
