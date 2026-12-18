// L4 LLM Workbench specialized network extensions container (M7·4).
//
// Self-contained SwiftUI presentation for the per-checkpoint asset registry,
// tuned-lens/SAE probes, MoE router/expert overrides, flow surgery and the
// scratch-only topology sandbox. Every panel declares the closed-model boundary,
// standing CrossModelDisclosure notice, resource caps, cooperative cancellation
// and honest unavailable reasons. No native capture, actuator, permission or
// inter-process module is imported or referenced.

import SwiftUI

public enum NetworkExtensionsAPI {
    public static let apiVersion = "m7.4.network-extensions.v1"
    public static let owningTicket = "M7·4"
    public static let disclosureLevel = "L4"
    public static let saeUnavailableState = "Unavailable for this checkpoint — no compatible SAE asset"
    public static let tunedLensUnavailableState = "Unavailable for this checkpoint — no compatible tuned lens asset"
    public static let denseNotMoEReason = "architecture_is_dense_not_moe"
    public static let scratchOnlyBadge = "Scratch-only · newly reinitialized model"
    public static let crossModelEquivalenceDisclaimer = "does not establish equivalence of hidden internals"
}

public enum NetworkExtensionKind: String, CaseIterable, Identifiable, Codable, Sendable {
    case moeRouterGate = "moe_router_gate"
    case moeExpertTopK = "moe_expert_topk"
    case tunedLensProbe = "tuned_lens_probe"
    case saeFeatureProbe = "sae_feature_probe"
    case attentionMaskOverride = "attention_mask_override"
    case layerSkip = "layer_skip"
    case layerReorder = "layer_reorder"
    case earlyExit = "early_exit"
    case scratchTopology = "scratch_topology"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .moeRouterGate: return "MoE router gate"
        case .moeExpertTopK: return "MoE expert top-k"
        case .tunedLensProbe: return "Tuned lens"
        case .saeFeatureProbe: return "SAE features"
        case .attentionMaskOverride: return "Attention mask"
        case .layerSkip: return "Layer skip"
        case .layerReorder: return "Layer reorder"
        case .earlyExit: return "Early exit"
        case .scratchTopology: return "Scratch topology"
        }
    }

    public var accessibilityIdentifier: String {
        "network.extension.kind.\(rawValue)"
    }
}

public enum NetworkTopologyActivation: String, CaseIterable, Identifiable, Codable, Sendable {
    case gelu = "gelu"
    case swiglu = "swiglu"
    case relu = "relu"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .gelu: return "GELU"
        case .swiglu: return "SwiGLU"
        case .relu: return "ReLU"
        }
    }
}

public enum NetworkExtensionsSection: String, CaseIterable, Identifiable, Sendable {
    case assetRegistry = "asset_registry"
    case saeAndTunedLens = "sae_and_tuned_lens"
    case moeRouter = "moe_router"
    case flowSurgery = "flow_surgery"
    case topologySandbox = "topology_sandbox"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .assetRegistry: return "Asset registry"
        case .saeAndTunedLens: return "SAE & tuned lens"
        case .moeRouter: return "MoE router"
        case .flowSurgery: return "Flow surgery"
        case .topologySandbox: return "Topology sandbox"
        }
    }

    public var symbolName: String {
        switch self {
        case .assetRegistry: return "checklist"
        case .saeAndTunedLens: return "square.stack.3d.up"
        case .moeRouter: return "arrow.triangle.branch"
        case .flowSurgery: return "slider.horizontal.3"
        case .topologySandbox: return "cube.transparent"
        }
    }

    public var accessibilityIdentifier: String {
        "network.section.\(rawValue)"
    }
}

public struct NetworkCrossModelDisclosureNotice: Equatable, Sendable {
    public let researchModel: String
    public let comparisonModel: String
    public let statement: String
    public let revealsHiddenInternals: Bool
    public let equivalenceOfHiddenInternalsDisclaimed: Bool

    public init(
        researchModel: String,
        comparisonModel: String,
        statement: String,
        revealsHiddenInternals: Bool = false,
        equivalenceOfHiddenInternalsDisclaimed: Bool = true
    ) {
        self.researchModel = researchModel
        self.comparisonModel = comparisonModel
        self.statement = statement
        self.revealsHiddenInternals = revealsHiddenInternals
        self.equivalenceOfHiddenInternalsDisclaimed = equivalenceOfHiddenInternalsDisclaimed
    }

    public static let sample = NetworkCrossModelDisclosureNotice(
        researchModel: "research model pip/reference-transformer-tiny-numpy@m5.3-v1 (deterministic_reference_transformer)",
        comparisonModel: "comparison model pip/reference-moe-tiny-numpy@m7.4-v1 (deterministic_reference_moe)",
        statement: "Inspecting or editing research model pip/reference-transformer-tiny-numpy@m5.3-v1 exposes only that model's own weights, activations, logits and KV cache. It does not reveal comparison model pip/reference-moe-tiny-numpy@m7.4-v1's hidden internals, and results measured on research model pip/reference-transformer-tiny-numpy@m5.3-v1 do not establish equivalence of hidden internals with comparison model pip/reference-moe-tiny-numpy@m7.4-v1."
    )
}

public struct NetworkExtensionEntrySummary: Identifiable, Equatable, Sendable {
    public var id: String { extensionID }
    public let extensionID: String
    public let kind: NetworkExtensionKind
    public let title: String
    public let requiredArchitecture: String
    public let requiredAssets: [String]
    public let version: String
    public let license: String
    public let provenance: String
    public let demonstratedOperation: String
    public let available: Bool
    public let reason: String

    public init(
        extensionID: String,
        kind: NetworkExtensionKind,
        title: String,
        requiredArchitecture: String,
        requiredAssets: [String],
        version: String,
        license: String,
        provenance: String,
        demonstratedOperation: String,
        available: Bool,
        reason: String
    ) {
        self.extensionID = extensionID
        self.kind = kind
        self.title = title
        self.requiredArchitecture = requiredArchitecture
        self.requiredAssets = requiredAssets
        self.version = version
        self.license = license
        self.provenance = provenance
        self.demonstratedOperation = demonstratedOperation
        self.available = available
        self.reason = reason
    }

    public static func sampleEntries() -> [NetworkExtensionEntrySummary] {
        [
            NetworkExtensionEntrySummary(
                extensionID: "moe_router_gate",
                kind: .moeRouterGate,
                title: "MoE router gate override",
                requiredArchitecture: "sparse_moe_transformer",
                requiredAssets: [],
                version: "1.0",
                license: "deterministic-reference-fixture",
                provenance: "M7·4 deterministic_reference_moe synthetic sparse MoE; real pretrained MoE verification unverified",
                demonstratedOperation: "Router gate override, expert top-k forcing, expert ablation and baseline reset parity",
                available: false,
                reason: "architecture_is_dense_not_moe: dense architecture cannot claim MoE support"
            ),
            NetworkExtensionEntrySummary(
                extensionID: "sae_feature_probe",
                kind: .saeFeatureProbe,
                title: "SAE feature probe",
                requiredArchitecture: "dense_transformer",
                requiredAssets: ["checkpoint_hash", "layer_index", "d_model", "asset_hash"],
                version: "1.0",
                license: "asset-specific",
                provenance: "per-checkpoint SHA-256-bound SAEAsset dictionary",
                demonstratedOperation: "Feature encoding, sparsity inspection, feature clamp/ablation and baseline restoration",
                available: false,
                reason: NetworkExtensionsAPI.saeUnavailableState
            )
        ]
    }
}

public struct NetworkResourceControl: Equatable, Sendable {
    public var maxCaptureBytes: Int
    public var stepCap: Int
    public var usedBytes: Int
    public var cancelRequested: Bool
    public let hardCapEnforced: Bool
    public let cancellationSupported: Bool

    public init(
        maxCaptureBytes: Int = 8_388_608,
        stepCap: Int = 200,
        usedBytes: Int = 0,
        cancelRequested: Bool = false,
        hardCapEnforced: Bool = true,
        cancellationSupported: Bool = true
    ) {
        self.maxCaptureBytes = maxCaptureBytes
        self.stepCap = stepCap
        self.usedBytes = usedBytes
        self.cancelRequested = cancelRequested
        self.hardCapEnforced = hardCapEnforced
        self.cancellationSupported = cancellationSupported
    }

    public var remainingBytes: Int {
        max(0, maxCaptureBytes - usedBytes)
    }
}

public final class NetworkExtensionsModel: ObservableObject {
    @Published public var selectedSection: NetworkExtensionsSection
    @Published public var entries: [NetworkExtensionEntrySummary]
    @Published public var crossModelNotice: NetworkCrossModelDisclosureNotice
    @Published public var resourceControl: NetworkResourceControl
    @Published public var checkedCheckpointLabel: String
    @Published public var cancellationStatus: String

    public init(
        selectedSection: NetworkExtensionsSection = .assetRegistry,
        entries: [NetworkExtensionEntrySummary] = NetworkExtensionEntrySummary.sampleEntries(),
        crossModelNotice: NetworkCrossModelDisclosureNotice = .sample,
        resourceControl: NetworkResourceControl = NetworkResourceControl(),
        checkedCheckpointLabel: String = "research model pip/reference-transformer-tiny-numpy@m5.3-v1 (deterministic_reference_transformer)",
        cancellationStatus: String = "idle"
    ) {
        self.selectedSection = selectedSection
        self.entries = entries
        self.crossModelNotice = crossModelNotice
        self.resourceControl = resourceControl
        self.checkedCheckpointLabel = checkedCheckpointLabel
        self.cancellationStatus = cancellationStatus
    }

    public func cancelCooperatively() {
        resourceControl.cancelRequested = true
        cancellationStatus = "cooperative cancellation requested; UI and Stop path remain responsive"
    }

    public static let sample = NetworkExtensionsModel()
}

public struct NetworkCrossModelDisclosureBanner: View {
    public let notice: NetworkCrossModelDisclosureNotice

    public init(notice: NetworkCrossModelDisclosureNotice) {
        self.notice = notice
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Cross-model disclosure notice")
                .font(.system(size: 11, weight: .semibold))
            Text(notice.statement)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("Local inspection does not reveal hidden internals of \(notice.comparisonModel) and does not establish equivalence of hidden internals.")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("network.cross-model.disclaimer")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("network.cross-model.notice")
        .accessibilityLabel(
            Text("Cross-model disclosure naming \(notice.researchModel) and \(notice.comparisonModel); local inspection does not reveal hidden internals and does not establish equivalence of hidden internals.")
        )
    }
}

public struct NetworkResourceControlView: View {
    public let control: NetworkResourceControl
    public let onCancel: () -> Void

    public init(control: NetworkResourceControl, onCancel: @escaping () -> Void = {}) {
        self.control = control
        self.onCancel = onCancel
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text("Resource caps & cooperative cancellation")
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text("\(control.usedBytes) / \(control.maxCaptureBytes) bytes")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Text("Hard cap enforced: \(control.hardCapEnforced ? "yes" : "no") · step cap: \(control.stepCap) · cancellation supported: \(control.cancellationSupported ? "yes" : "no") · remaining bytes: \(control.remainingBytes)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            Button {
                onCancel()
            } label: {
                Label(control.cancelRequested ? "Cancellation requested" : "Cancel cooperatively", systemImage: "stop.circle")
                    .font(.system(size: 11, weight: .medium))
            }
            .disabled(!control.cancellationSupported || control.cancelRequested)
            .accessibilityIdentifier("network.resource.cancel")
            .accessibilityLabel(Text("Cancel cooperatively; stops the bounded capture or sandbox job without blocking the UI or Stop path"))
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("network.resource.control")
        .accessibilityLabel(Text("Resource cap and cooperative cancellation controls: hard cap enforced, step cap \(control.stepCap), cooperative cancellation available."))
    }
}

public struct NetworkExtensionsView: View {
    public static let disclosureLevel = "L4"
    public static let owningTicket = "M7·4"
    public static let apiVersion = NetworkExtensionsAPI.apiVersion

    @StateObject private var model: NetworkExtensionsModel

    public init(model: NetworkExtensionsModel = NetworkExtensionsModel()) {
        _model = StateObject(wrappedValue: model)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            isolationBanner
            NetworkCrossModelDisclosureBanner(notice: model.crossModelNotice)
            NetworkResourceControlView(control: model.resourceControl) {
                model.cancelCooperatively()
            }
            sectionTabs
            Divider()
            PipLabExplainer(lab: "netext", section: model.selectedSection.rawValue)
            sectionContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("network.extensions.root")
        .accessibilityLabel(
            Text("LLM Workbench specialized network extensions. \(L4Isolation.badge). Isolated predict-only research with per-checkpoint asset compatibility, cross-model disclosure, resource caps and cooperative cancellation.")
        )
        .accessibilityHint(
            Text("Choose asset registry, SAE and tuned lens probes, MoE router gate, flow surgery or scratch topology sandbox.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Network Extensions")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(NetworkExtensionsAPI.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M7·4"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only research: zero live desktop input. Research model identity stays distinct from the everyday VLM.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("network.extensions.isolation.banner")
        .accessibilityLabel(Text("Isolated predict-only research with zero live desktop input."))
    }

    private var sectionTabs: some View {
        HStack(spacing: 8) {
            ForEach(NetworkExtensionsSection.allCases) { section in
                Button {
                    model.selectedSection = section
                } label: {
                    Label(section.title, systemImage: section.symbolName)
                        .font(.system(size: 11, weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            Capsule().fill(
                                model.selectedSection == section
                                    ? Color.accentColor.opacity(0.16)
                                    : Color.secondary.opacity(0.08)
                            )
                        )
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(section.accessibilityIdentifier)
                .accessibilityLabel(Text(section.title))
                .keyboardShortcut(sectionShortcut(section), modifiers: [.command])
            }
            Spacer(minLength: 0)
        }
    }

    private func sectionShortcut(_ section: NetworkExtensionsSection) -> KeyEquivalent {
        switch section {
        case .assetRegistry: return KeyEquivalent("1")
        case .saeAndTunedLens: return KeyEquivalent("2")
        case .moeRouter: return KeyEquivalent("3")
        case .flowSurgery: return KeyEquivalent("4")
        case .topologySandbox: return KeyEquivalent("5")
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch model.selectedSection {
        case .assetRegistry:
            AssetRegistryView(model: model)
        case .saeAndTunedLens:
            SAEAndTunedLensView(model: model)
        case .moeRouter:
            MoERouterView(model: model)
        case .flowSurgery:
            FlowSurgeryView(model: model)
        case .topologySandbox:
            TopologySandboxView(model: model)
        }
    }
}

struct NetworkExtensionsView_Previews: PreviewProvider {
    static var previews: some View {
        NetworkExtensionsView()
    }
}
