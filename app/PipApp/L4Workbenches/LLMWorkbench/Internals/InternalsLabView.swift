// L4 LLM Workbench internals lab container (M7·1).
//
// Self-contained SwiftUI presentation for the core token/embedding,
// activation-surgery, baseline-logit-lens and gradient-saliency panels. Every
// panel declares the closed-model boundary, standing CrossModelDisclosure
// notice, hard capture byte-cap gauge and honest unavailable reasons. No native
// capture, actuator, permission or inter-process module is imported or referenced.
//
// P3·2: with a live `PipInternalsStore` (shared by the chat window, or built
// here from an attached Labs transport) every panel runs real white-box probes
// on a local MLX checkpoint through `/v1/labs/internals/*`; a shared prompt &
// model header carries the Ollama black-box disclosure and the one-click
// "Run Probe on Local MLX" action. Without a transport the M7·1 sample fixtures
// are shown, labelled as samples.

import SwiftUI

public enum InternalsPanelID: String, CaseIterable, Identifiable, Sendable {
    case tokenizerEmbedding = "tokenizer_embedding"
    case activationSurgery = "activation_surgery"
    case logitLens = "logit_lens"
    case gradientSaliency = "gradients"

    public var id: String { rawValue }

    /// Panel that renders one live white-box probe.
    public static func forOperation(_ operation: LabInternalsOperation) -> InternalsPanelID {
        switch operation {
        case .tokenize: return .tokenizerEmbedding
        case .logitLens: return .logitLens
        case .steer: return .activationSurgery
        case .saliency: return .gradientSaliency
        }
    }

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

    @Environment(\.pipTheme) private var theme
    @Environment(\.pipLabsTransport) private var labsTransport
    @Environment(\.pipInternalsInspectSequence) private var inspectSequence
    @StateObject private var model: InternalsLabModel
    @StateObject private var ownStore: PipInternalsStore
    @State private var detailsExpanded = false
    private let liveStore: PipInternalsStore?

    public init(model: InternalsLabModel = InternalsLabModel(), liveStore: PipInternalsStore? = nil) {
        _model = StateObject(wrappedValue: model)
        _ownStore = StateObject(wrappedValue: PipInternalsStore())
        self.liveStore = liveStore
    }

    /// The live store driving real probes: the shared chat store, else one bound
    /// to the Labs transport (separate L4 window); nil = sample fixtures only.
    private var activeStore: PipInternalsStore? {
        if let liveStore { return liveStore }
        return labsTransport != nil ? ownStore : nil
    }

    private var transportIdentity: ObjectIdentifier? {
        labsTransport.map { ObjectIdentifier($0) }
    }

    private func isPanelAvailable(_ panel: InternalsPanelID) -> Bool {
        activeStore != nil || model.isAvailable(panel)
    }

    private func applyRequestedPanel() {
        guard let store = activeStore, let requested = store.requestedPanel else { return }
        model.selectedPanel = InternalsPanelID.forOperation(requested)
        store.requestedPanel = nil
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
                header
                statusStrip
                if detailsExpanded || (!model.parityGateEnabled && activeStore == nil) {
                    detailsDrawer
                }
                if let store = activeStore {
                    InternalsLiveProbeHeader(store: store)
                }
            }
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.top, 14)
            .padding(.bottom, 6)

            panelTabs
                .padding(.horizontal, PipSpacing.betweenControls)
            PipHairline(.horizontal)

            panelContent
                .environment(\.pipEmbeddedInLabsParent, true)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(theme.palette.canvas.swiftUIColor)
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
        .task(id: transportIdentity) {
            guard liveStore == nil, let labsTransport else { return }
            ownStore.attachTransport(labsTransport)
            await ownStore.refreshCapabilities()
        }
        .onAppear { applyRequestedPanel() }
        .onChange(of: inspectSequence) { _, _ in applyRequestedPanel() }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
            Text("LLM Internals Lab")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Spacer(minLength: 0)
            Text("L4 · \(InternalsTabRegistration.owningTicket)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel(Text("Disclosure level L4, owned by M7·1"))
        }
    }

    private var statusStrip: some View {
        HStack(spacing: 10) {
            HStack(spacing: 4) {
                Image(systemName: "lock.shield")
                    .font(.system(size: 11))
                    .accessibilityHidden(true)
                Text(L4Isolation.badge)
                    .lineLimit(1)
            }
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .accessibilityLabel(Text(L4Isolation.badge))

            Text("·")
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)

            Text("Capture \(model.captureGauge.percentLabel) · \(model.captureGauge.usedBytes / 1024) KB / \(model.captureGauge.maxBytes / 1_048_576) MB")
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .lineLimit(1)

            Spacer(minLength: 0)

            Button {
                detailsExpanded.toggle()
            } label: {
                HStack(spacing: 3) {
                    Text(detailsExpanded ? "Hide details" : "Details")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    Image(systemName: "chevron.right")
                        .rotationEffect(.degrees(detailsExpanded ? 90 : 0))
                        .font(.system(size: 9, weight: .semibold))
                        .accessibilityHidden(true)
                }
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(Text(detailsExpanded ? "Hide lab notices and details" : "Show lab notices and details"))
        }
        .font(PipTypeRole.caption.font(in: theme))
    }

    private var detailsDrawer: some View {
        VStack(alignment: .leading, spacing: 8) {
            isolationBanner
            InternalsClosedModelBoundaryBanner(
                available: model.parityGateEnabled,
                reason: model.closedModelBoundaryReason
            )
            InternalsCrossModelDisclosureBanner(notice: model.crossModelNotice)
            InternalsCaptureBudgetGaugeView(gauge: model.captureGauge)
            InternalsDisabledPanelReasonsView(panels: model.panels)
        }
        .padding(12)
        .background(theme.palette.panel.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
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
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 16) {
                ForEach(InternalsPanelID.allCases) { panel in
                    PipUnderlineTab(
                        panel.title,
                        isSelected: model.selectedPanel == panel,
                        role: .metadata,
                        trailingSymbol: isPanelAvailable(panel) ? nil : "lock.slash"
                    ) {
                        model.selectedPanel = panel
                    }
                    .disabled(!isPanelAvailable(panel))
                    .accessibilityIdentifier(panel.accessibilityIdentifier)
                    .accessibilityLabel(
                        Text(isPanelAvailable(panel) ? panel.title : "\(panel.title), unavailable")
                    )
                    .accessibilityHint(
                        Text(isPanelAvailable(panel) ? "" : (model.availability(for: panel)?.reason ?? "panel disabled"))
                    )
                }
            }
        }
    }

    @ViewBuilder
    private var panelContent: some View {
        if let availability = model.availability(for: model.selectedPanel),
           !isPanelAvailable(model.selectedPanel) {
            InternalsUnavailablePanelNoticeView(availability: availability)
        } else {
            switch model.selectedPanel {
            case .tokenizerEmbedding:
                TokenizerEmbeddingView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice, liveStore: activeStore)
            case .activationSurgery:
                ActivationSurgeryView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice, liveStore: activeStore)
            case .logitLens:
                LogitLensView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice, liveStore: activeStore)
            case .gradientSaliency:
                GradientSaliencyView(gauge: model.captureGauge, crossModelNotice: model.crossModelNotice, liveStore: activeStore)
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

// MARK: - P3·2 live white-box components (shared by the four panels)

/// Honest provenance pill for a live probe result (or the sample fixture).
public struct InternalsProvenancePill: View {
    public let kind: LabProvenanceKind
    public let evidence: String?

    public init(kind: LabProvenanceKind, evidence: String? = nil) {
        self.kind = kind
        self.evidence = evidence
    }

    public var body: some View {
        HStack(spacing: 4) {
            Image(systemName: kind.symbolName)
                .font(.system(size: 9, weight: .semibold))
                .accessibilityHidden(true)
            Text(evidence.map { "\(kind.label) · \($0)" } ?? kind.label)
                .font(.system(size: 10, weight: .semibold))
                .lineLimit(1)
        }
        .padding(.horizontal, 7)
        .padding(.vertical, 2)
        .background(
            Capsule().fill(kind == .liveMLX ? Color.green.opacity(0.18) : Color.secondary.opacity(0.14))
        )
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.live.provenance")
        .accessibilityLabel(Text("Provenance: \(kind.label)\(evidence.map { ", \($0)" } ?? "")"))
    }
}

/// Error / status line shared by the live panels.
public struct InternalsLiveMessageView: View {
    public let error: String?
    public let isRunning: Bool
    public let runningLabel: String

    public init(error: String?, isRunning: Bool, runningLabel: String) {
        self.error = error
        self.isRunning = isRunning
        self.runningLabel = runningLabel
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if isRunning {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(runningLabel)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                .accessibilityIdentifier("internals.live.running")
            }
            if let error {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .accessibilityIdentifier("internals.live.error")
            }
        }
    }
}

/// Disclosure list returned by the daemon with every probe.
public struct InternalsLiveDisclosuresView: View {
    public let header: LabInternalsHeader

    public init(header: LabInternalsHeader) {
        self.header = header
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("\(header.architecture.summary) · \(header.timing.totalMs) ms\(header.memory.map { " · peak \($0.peakBytes / 1_048_576) MB" } ?? "")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            ForEach(Array((header.architecture.notes + header.disclosures).enumerated()), id: \.offset) { _, line in
                Text("• \(line)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .textSelection(.enabled)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("internals.live.disclosures")
        .accessibilityLabel(Text("Probe disclosures: measurements describe only the local checkpoint and do not reveal hidden internals of other models."))
    }
}

/// Shared prompt & model header: one prompt drives all four live probes, the
/// probe checkpoint is explicit, and a black-box provider (Ollama) is disclosed
/// with a one-click switch to a local MLX checkpoint.
public struct InternalsLiveProbeHeader: View {
    @ObservedObject private var store: PipInternalsStore

    public init(store: PipInternalsStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if let inspected = store.lastInspect {
                Label("Prompt copied from the user message before chat turn \(inspected.turnId.prefix(8))", systemImage: "scope")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("internals.live.inspected-turn")
                Text("Probes use the text below with the selected template setting. Earlier messages and tool activity are omitted.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            TextField("Prompt for all four probes", text: $store.prompt, axis: .vertical)
                .lineLimit(1...4)
                .font(.system(size: 11, design: .monospaced))
                .textFieldStyle(.roundedBorder)
                .accessibilityIdentifier("internals.live.prompt")
                .accessibilityLabel(Text("Prompt for tokenizer, logit lens, steering and saliency probes"))
            HStack(spacing: 8) {
                Toggle("Chat template", isOn: $store.useChatTemplate)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 10))
                    .accessibilityIdentifier("internals.live.chat-template")
                TextField("Local MLX checkpoint (empty = active Local MLX model)", text: $store.probeModelId)
                    .font(.system(size: 10, design: .monospaced))
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("internals.live.model")
                if !store.localMlxModelIds.isEmpty {
                    Menu("Local MLX") {
                        ForEach(store.localMlxModelIds, id: \.self) { modelId in
                            Button(modelId) { store.probeModelId = modelId }
                        }
                    }
                    .menuStyle(.borderlessButton)
                    .fixedSize()
                    .font(.system(size: 10))
                    .accessibilityIdentifier("internals.live.model-menu")
                }
                Button("Tokenize + Lens") {
                    Task { await store.runInspectProbes() }
                }
                .disabled(!store.canRunProbes || store.isRunning(.logitLens) || store.isRunning(.tokenize))
                .keyboardShortcut(.return, modifiers: [.command, .option])
                .font(.system(size: 10))
                .accessibilityIdentifier("internals.live.run-inspect")
                .accessibilityLabel(Text("Run tokenizer and logit lens probes on the prompt"))
            }
            if let disclosure = store.blackBoxDisclosure {
                VStack(alignment: .leading, spacing: 4) {
                    Label(disclosure, systemImage: "shippingbox")
                        .font(.system(size: 10))
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("internals.live.blackbox-disclosure")
                    Button {
                        Task { await store.runProbeOnLocalMLX() }
                    } label: {
                        Label(
                            store.suggestedLocalModelId.map { "Run Probe on Local MLX (\($0))" } ?? "Run Probe on Local MLX",
                            systemImage: "cpu"
                        )
                        .font(.system(size: 10, weight: .semibold))
                    }
                    .disabled(store.suggestedLocalModelId == nil || !store.isConnected)
                    .keyboardShortcut("m", modifiers: [.command, .option])
                    .accessibilityIdentifier("internals.live.run-local-mlx")
                    .accessibilityLabel(Text("Run probe on local MLX checkpoint instead of the black-box provider"))
                }
                .padding(6)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.orange.opacity(0.10)))
            }
            if let status = store.statusMessage {
                Text(status)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                    .textSelection(.enabled)
                    .accessibilityIdentifier("internals.live.status")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("internals.live.header")
    }
}

/// Monospace-friendly display of a token string (spaces and newlines visible).
public enum InternalsTokenDisplay {
    public static func visible(_ text: String) -> String {
        if text.isEmpty { return "∅" }
        return text
            .replacingOccurrences(of: "\n", with: "↵")
            .replacingOccurrences(of: "\t", with: "⇥")
            .replacingOccurrences(of: " ", with: "·")
    }

    public static func percent(_ value: Double) -> String {
        let tenths = (value * 1000).rounded() / 10
        return "\(tenths)%"
    }

    public static func fixed(_ value: Double, digits: Int = 3) -> String {
        let scale = pow(10.0, Double(digits))
        return "\((value * scale).rounded() / scale)"
    }
}

struct InternalsLabView_Previews: PreviewProvider {
    static var previews: some View {
        InternalsLabView()
    }
}
