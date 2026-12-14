// L4 LLM Workbench internals lab container (M7·1).
//
// Self-contained SwiftUI presentation for the core token/embedding,
// activation-surgery, baseline-logit-lens and gradient-saliency panels. Every
// panel declares the closed-model boundary, standing CrossModelDisclosure
// notice, hard capture byte-cap gauge and honest unavailable reasons. No native
// capture, actuator, permission or inter-process module is imported or referenced.

import SwiftUI

public enum InternalsPanelID: String, CaseIterable, Identifiable, Sendable {
    case tokenizerEmbedding = "tokenizer_embedding"
    case activationSurgery = "activation_surgery"
    case logitLens = "logit_lens"
    case gradientSaliency = "gradients"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .tokenizerEmbedding: return "Tokenizer & Embeddings"
        case .activationSurgery: return "Activation Surgery"
        case .logitLens: return "Logit Lens"
        case .gradientSaliency: return "Gradient & Saliency"
        }
    }

    public var symbolName: String {
        switch self {
        case .tokenizerEmbedding: return "textformat.abc"
        case .activationSurgery: return "scissors"
        case .logitLens: return "square.stack.3d.up"
        case .gradientSaliency: return "chart.bar.xaxis"
        }
    }

    public var accessibilityIdentifier: String {
        "internals.tab.\(rawValue)"
    }
}

public struct InternalsPanelAvailability: Identifiable, Equatable, Sendable {
    public var id: String { panelID }
    public let panelID: String
    public let title: String
    public let available: Bool
    public let reason: String
    public let missingCapabilities: [String]

    public init(
        panelID: String,
        title: String,
        available: Bool,
        reason: String,
        missingCapabilities: [String] = []
    ) {
        self.panelID = panelID
        self.title = title
        self.available = available
        self.reason = reason
        self.missingCapabilities = missingCapabilities
    }

    public static func sampleAvailable() -> [InternalsPanelAvailability] {
        [
            InternalsPanelAvailability(
                panelID: "prompt_template",
                title: "Prompt & Template",
                available: true,
                reason: "exact token IDs and template probes passed"
            ),
            InternalsPanelAvailability(
                panelID: "tokenizer_embedding",
                title: "Tokenizer & Embeddings",
                available: true,
                reason: "all required probes and parity checks passed for this panel"
            ),
            InternalsPanelAvailability(
                panelID: "forward_inspection",
                title: "Forward Inspection",
                available: true,
                reason: "all required probes and parity checks passed for this panel"
            ),
            InternalsPanelAvailability(
                panelID: "logit_lens",
                title: "Logit Lens",
                available: true,
                reason: "all required probes and parity checks passed for this panel"
            ),
            InternalsPanelAvailability(
                panelID: "gradients",
                title: "Gradients & Saliency",
                available: true,
                reason: "all required probes and parity checks passed for this panel"
            ),
            InternalsPanelAvailability(
                panelID: "activation_surgery",
                title: "Activation Surgery",
                available: true,
                reason: "all required probes and parity checks passed for this panel"
            )
        ]
    }

    public static func sampleUnavailableClosedAPI() -> [InternalsPanelAvailability] {
        [
            InternalsPanelAvailability(
                panelID: "prompt_template",
                title: "Prompt & Template",
                available: false,
                reason: "remote/closed API exposes no local tokenizer internals; local-only panel disabled",
                missingCapabilities: ["exact_token_ids"]
            ),
            InternalsPanelAvailability(
                panelID: "tokenizer_embedding",
                title: "Tokenizer & Embeddings",
                available: false,
                reason: "closed API exposes no local weights, activations or bounded tensor handles",
                missingCapabilities: ["activation_edit", "activation_tap", "raw_logits"]
            ),
            InternalsPanelAvailability(
                panelID: "forward_inspection",
                title: "Forward Inspection",
                available: false,
                reason: "closed API exposes no local weights or activation taps",
                missingCapabilities: ["activation_tap", "raw_logits"]
            ),
            InternalsPanelAvailability(
                panelID: "logit_lens",
                title: "Logit Lens",
                available: false,
                reason: "closed API exposes no intermediate residual streams",
                missingCapabilities: ["activation_tap", "raw_logits"]
            ),
            InternalsPanelAvailability(
                panelID: "gradients",
                title: "Gradients & Saliency",
                available: false,
                reason: "closed API exposes no local backward gradients",
                missingCapabilities: ["backward_gradient", "raw_logits"]
            ),
            InternalsPanelAvailability(
                panelID: "activation_surgery",
                title: "Activation Surgery",
                available: false,
                reason: "closed API exposes no local activation edit or reset hooks",
                missingCapabilities: ["activation_edit", "baseline_reset"]
            )
        ]
    }
}

public struct InternalsCaptureGaugeModel: Equatable, Sendable {
    public let usedBytes: Int
    public let maxBytes: Int
    public let peakBytes: Int
    public let overflowPolicy: String
    public let hardCapEnforced: Bool
    public let cancellationSupported: Bool

    public init(
        usedBytes: Int,
        maxBytes: Int,
        peakBytes: Int,
        overflowPolicy: String = "reject",
        hardCapEnforced: Bool = true,
        cancellationSupported: Bool = true
    ) {
        self.usedBytes = usedBytes
        self.maxBytes = maxBytes
        self.peakBytes = peakBytes
        self.overflowPolicy = overflowPolicy
        self.hardCapEnforced = hardCapEnforced
        self.cancellationSupported = cancellationSupported
    }

    public var gaugeFraction: Double {
        guard maxBytes > 0 else { return 1.0 }
        return min(1.0, Double(usedBytes) / Double(maxBytes))
    }

    public var remainingBytes: Int {
        max(0, maxBytes - usedBytes)
    }

    public var percentLabel: String {
        let tenths = Int((gaugeFraction * 1000.0).rounded())
        return "\(tenths / 10).\(tenths % 10)%"
    }

    public var policyLabel: String {
        overflowPolicy == "evict_lru" ? "LRU eviction" : "reject overflow"
    }

    public static let sample = InternalsCaptureGaugeModel(
        usedBytes: 263_680,
        maxBytes: 8_388_608,
        peakBytes: 263_680,
        overflowPolicy: "reject"
    )
}

public struct InternalsCrossModelNotice: Equatable, Sendable {
    public let localModel: String
    public let closedOrEverydayModel: String
    public let statement: String
    public let revealsHiddenInternals: Bool

    public init(
        localModel: String,
        closedOrEverydayModel: String,
        statement: String,
        revealsHiddenInternals: Bool = false
    ) {
        self.localModel = localModel
        self.closedOrEverydayModel = closedOrEverydayModel
        self.statement = statement
        self.revealsHiddenInternals = revealsHiddenInternals
    }

    public static let sample = InternalsCrossModelNotice(
        localModel: "research model pip/reference-transformer-tiny-numpy@m5.3-v1",
        closedOrEverydayModel: "closed/remote model vendor/closed-vlm",
        statement: "Inspecting or editing research model pip/reference-transformer-tiny-numpy@m5.3-v1 exposes only that local model's own weights, activations, logits and KV cache. It does not reveal closed/remote model vendor/closed-vlm's hidden internals, and results measured on the local reference model are never evidence about the closed/remote model."
    )
}

public final class InternalsLabModel: ObservableObject {
    @Published public var selectedPanel: InternalsPanelID
    @Published public var parityGateEnabled: Bool
    @Published public var closedModelBoundaryReason: String
    @Published public var panels: [InternalsPanelAvailability]
    @Published public var captureGauge: InternalsCaptureGaugeModel
    @Published public var crossModelNotice: InternalsCrossModelNotice

    public init(
        selectedPanel: InternalsPanelID = .tokenizerEmbedding,
        parityGateEnabled: Bool = true,
        closedModelBoundaryReason: String = "Local open-weight/reference checkpoint passed the reference parity and no-op gate. Closed or remote API models expose no local weights, activations, gradients or bounded tensor handles, so local-only panels stay disabled with an explicit reason.",
        panels: [InternalsPanelAvailability] = InternalsPanelAvailability.sampleAvailable(),
        captureGauge: InternalsCaptureGaugeModel = .sample,
        crossModelNotice: InternalsCrossModelNotice = .sample
    ) {
        self.selectedPanel = selectedPanel
        self.parityGateEnabled = parityGateEnabled
        self.closedModelBoundaryReason = closedModelBoundaryReason
        self.panels = panels
        self.captureGauge = captureGauge
        self.crossModelNotice = crossModelNotice
    }

    public func availability(for panel: InternalsPanelID) -> InternalsPanelAvailability? {
        panels.first { $0.panelID == panel.rawValue }
    }

    public func isAvailable(_ panel: InternalsPanelID) -> Bool {
        parityGateEnabled && (availability(for: panel)?.available ?? false)
    }

    public static func sampleClosedAPI() -> InternalsLabModel {
        InternalsLabModel(
            parityGateEnabled: false,
            panels: InternalsPanelAvailability.sampleUnavailableClosedAPI()
        )
    }
}

/// Registers the M7 LLM tab through the frozen M5·1 registry seam without
/// editing the shell or M5·4 Compare views.
public enum InternalsTabRegistration {
    public static let tab: L4WorkbenchTab = .llm
    public static let owningTicket = "M7·1"
    public static let registrationID = "llm"
    public static let disclosureLevel = "L4"
    public static let apiVersion = "m7.1.llm-internals.v1"

    @discardableResult
    public static func register(in registry: L4WorkbenchRegistry = .shared) throws -> Bool {
        try registry.register(.llm) { AnyView(InternalsLabView()) }
        return true
    }
}

public struct InternalsClosedModelBoundaryBanner: View {
    public let available: Bool
    public let reason: String

    public init(available: Bool, reason: String) {
        self.available = available
        self.reason = reason
    }

    public var body: some View {
        Label(
            available
                ? "Closed-model boundary: local-only panels enabled on the pinned local checkpoint. \(reason)"
                : "Closed-model boundary: \(reason)",
            systemImage: available ? "checkmark.shield" : "lock.slash"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("internals.closed-model.banner")
        .accessibilityLabel(
            Text(available ? "Closed-model boundary notice: local-only panels enabled." : "Closed-model boundary notice: local-only panels disabled with reason.")
        )
    }
}

public struct InternalsCrossModelDisclosureBanner: View {
    public let notice: InternalsCrossModelNotice

    public init(notice: InternalsCrossModelNotice) {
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
            Text("Local inspection does not reveal hidden internals of \(notice.closedOrEverydayModel).")
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("internals.cross-model.reveals-false")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.cross-model.notice")
        .accessibilityLabel(
            Text("Cross-model disclosure: local inspection does not reveal hidden internals of \(notice.closedOrEverydayModel).")
        )
    }
}

public struct InternalsCaptureBudgetGaugeView: View {
    public let gauge: InternalsCaptureGaugeModel

    public init(gauge: InternalsCaptureGaugeModel) {
        self.gauge = gauge
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text("Capture byte-cap gauge")
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text("\(gauge.usedBytes) / \(gauge.maxBytes) bytes · \(gauge.percentLabel)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            ProgressView(value: gauge.gaugeFraction, total: 1.0)
                .accessibilityLabel(Text("Capture byte cap usage percent \(gauge.percentLabel)"))
            Text("Hard cap enforced: \(gauge.hardCapEnforced ? "yes" : "no") · overflow: \(gauge.policyLabel) · peak \(gauge.peakBytes) bytes · cancellation safe: \(gauge.cancellationSupported ? "yes" : "no")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            Text("Overflow raises CaptureBudgetExceededError under reject policy or evicts oldest non-pinned captures under LRU; capture never blocks the UI or Stop path.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.capture.gauge")
        .accessibilityLabel(
            Text("Capture byte-cap gauge: \(gauge.usedBytes) of \(gauge.maxBytes) bytes used, hard cap enforced, overflow policy \(gauge.policyLabel).")
        )
    }
}

public struct InternalsUnavailablePanelNoticeView: View {
    public let availability: InternalsPanelAvailability

    public init(availability: InternalsPanelAvailability) {
        self.availability = availability
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label("\(availability.title) unavailable", systemImage: "lock.slash")
                .font(.system(size: 12, weight: .semibold))
            Text(availability.reason)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if !availability.missingCapabilities.isEmpty {
                Text("Missing M5·3 capabilities: \(availability.missingCapabilities.joined(separator: ", "))")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.panel.unavailable")
        .accessibilityLabel(Text("\(availability.title) unavailable: \(availability.reason)"))
    }
}

public struct InternalsLabView: View {
    public static let disclosureLevel = "L4"
    public static let owningTicket = "M7·1"

    @StateObject private var model: InternalsLabModel

    public init(model: InternalsLabModel = InternalsLabModel()) {
        _model = StateObject(wrappedValue: model)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            isolationBanner
            InternalsClosedModelBoundaryBanner(
                available: model.parityGateEnabled,
                reason: model.closedModelBoundaryReason
            )
            InternalsCrossModelDisclosureBanner(notice: model.crossModelNotice)
            InternalsCaptureBudgetGaugeView(gauge: model.captureGauge)
            panelTabs
            Divider()
            InternalsDisabledPanelReasonsView(panels: model.panels)
            Divider()
            panelContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.lab.root")
        .accessibilityLabel(
            Text("LLM internals lab. \(L4Isolation.badge). Isolated predict-only research with closed-model boundary, cross-model disclosure and hard capture byte cap.")
        )
        .accessibilityHint(
            Text("Choose tokenizer and embeddings, activation surgery, baseline logit lens or gradient and saliency.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("LLM Internals Lab")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(InternalsTabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M7·1"))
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
        .accessibilityIdentifier("internals.isolation.banner")
        .accessibilityLabel(Text("Isolated predict-only research with zero live desktop input."))
    }

    private var panelTabs: some View {
        HStack(spacing: 8) {
            ForEach(InternalsPanelID.allCases) { panel in
                Button {
                    model.selectedPanel = panel
                } label: {
                    Label(panel.title, systemImage: panel.symbolName)
                        .font(.system(size: 11, weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            Capsule().fill(
                                model.selectedPanel == panel
                                    ? Color.accentColor.opacity(0.16)
                                    : Color.secondary.opacity(0.08)
                            )
                        )
                }
                .buttonStyle(.plain)
                .disabled(!model.isAvailable(panel))
                .accessibilityIdentifier(panel.accessibilityIdentifier)
                .accessibilityLabel(
                    Text(model.isAvailable(panel) ? panel.title : "\(panel.title), unavailable")
                )
                .accessibilityHint(
                    Text(model.isAvailable(panel) ? "" : (model.availability(for: panel)?.reason ?? "panel disabled"))
                )
            }
            Spacer(minLength: 0)
        }
    }

    @ViewBuilder
    private var panelContent: some View {
        if let availability = model.availability(for: model.selectedPanel),
           !model.isAvailable(model.selectedPanel) {
            InternalsUnavailablePanelNoticeView(availability: availability)
        } else {
            switch model.selectedPanel {
            case .tokenizerEmbedding:
                TokenizerEmbeddingView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice)
            case .activationSurgery:
                ActivationSurgeryView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice)
            case .logitLens:
                LogitLensView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice)
            case .gradientSaliency:
                GradientSaliencyView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice)
            }
        }
    }
}

public struct InternalsDisabledPanelReasonsView: View {
    public let panels: [InternalsPanelAvailability]

    public init(panels: [InternalsPanelAvailability]) {
        self.panels = panels
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Unsupported-panel reasons")
                .font(.system(size: 11, weight: .semibold))
            ForEach(panels) { panel in
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    Image(systemName: panel.available ? "checkmark.circle" : "lock.slash")
                        .font(.system(size: 10))
                        .accessibilityHidden(true)
                    Text("\(panel.title): \(panel.available ? "available" : panel.reason)")
                        .font(.system(size: 10))
                        .foregroundStyle(panel.available ? Color.secondary : Color.primary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityIdentifier("internals.panel.reason.\(panel.panelID)")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.unsupported-panels")
        .accessibilityLabel(Text("Unsupported panel reasons and availability per pause-gate capability report."))
    }
}

struct InternalsLabView_Previews: PreviewProvider {
    static var previews: some View {
        InternalsLabView()
    }
}
