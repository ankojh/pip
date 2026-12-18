// L4 RSI Studio container (M9·1).
//
// Self-contained SwiftUI (no native capture, actuator, permission or IPC module).
// Hosts the five-stage Tier A RSI cycle pipeline, five-stage gate decision view,
// immutable content-addressed lineage DAG and immutable policy/split-firewall
// surface. Tier B/C execution, population/crossover search execution, atomic
// profile pointer promotion and the live post-promotion watchdog are explicitly
// owned by M9·2; M9·1 renders only inspectable engine state.

import SwiftUI

public enum RSIStudioDisplay {
    /// Deterministic display prefix; real SHA-256 digests come from the engine.
    public static func prefix(_ text: String, length: Int = 12) -> String {
        String(text.prefix(length))
    }
}

public enum RSIStudioRegistration {
    public static let owningTicket = "M9·1"
    public static let disclosureLevel = "L4"
    public static let registrationID = "rsi"
    public static let apiVersion = "m9.1.rsi-studio.v1"
    public static let tierAExecutable = true
    public static let tierBExecutionOwner = "M9·2"
    public static let tierCExecutionOwner = "M9·2"
    public static let populationSearchOwner = "M9·2"
    public static let atomicPointerPromotionOwner = "M9·2"
    public static let liveWatchdogOwner = "M9·2"
    public static let pointerSwapPerformedInM91 = false
    public static let liveWatchdogAttachedInM91 = false
    public static let promotionService = "m5.3.AtomicProfilePointerService"
}

public enum RSIStudioSection: String, CaseIterable, Identifiable, Sendable {
    case pipeline
    case gates
    case lineage
    case policy

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .pipeline: return "Cycle pipeline"
        case .gates: return "Gate decisions"
        case .lineage: return "Lineage DAG"
        case .policy: return "Policy & firewall"
        }
    }

    public var symbolName: String {
        switch self {
        case .pipeline: return "arrow.triangle.2.circlepath"
        case .gates: return "checkmark.seal"
        case .lineage: return "point.3.connected.trianglepath.dotted"
        case .policy: return "lock.shield"
        }
    }

    public var accessibilityIdentifier: String {
        "rsi.section.\(rawValue)"
    }
}

/// Root L4 RSI Studio view.
public struct RSIStudioView: View {
    public static let owningTicket = RSIStudioRegistration.owningTicket
    public static let disclosureLevel = RSIStudioRegistration.disclosureLevel

    @Environment(\.pipTheme) private var theme
    @Environment(\.pipComparePromotionStore) private var liveStore
    @State private var selectedSection: RSIStudioSection
    @State private var detailsExpanded = false
    public let pipeline: RSICyclePipelineSnapshot
    public let gateDecision: RSIGateDecisionSnapshot
    public let lineage: RSILineageDAGSnapshot
    public let policyAndFirewall: RSIPolicyFirewallSnapshot

    public init(
        pipeline: RSICyclePipelineSnapshot = .sample(),
        gateDecision: RSIGateDecisionSnapshot = .sample(),
        lineage: RSILineageDAGSnapshot = .sample(),
        policyAndFirewall: RSIPolicyFirewallSnapshot = .sample(),
        initialSection: RSIStudioSection = .pipeline
    ) {
        self.pipeline = pipeline
        self.gateDecision = gateDecision
        self.lineage = lineage
        self.policyAndFirewall = policyAndFirewall
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
                header
                statusStrip
                if detailsExpanded {
                    VStack(alignment: .leading, spacing: 8) {
                        isolationBanner
                        boundaryNotice
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(theme.palette.panel.swiftUIColor)
                    .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
                    .overlay(
                        RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                            .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                    )
                }
            }
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.top, 14)
            .padding(.bottom, 6)

            sectionTabs
                .padding(.horizontal, PipSpacing.betweenControls)
            PipHairline(.horizontal)
            ScrollView {
                VStack(alignment: .leading, spacing: 12) {
                    PipLabExplainer(lab: "rsi_studio", section: selectedSection.rawValue)
                    if let liveStore {
                        PipLivePromotionGatePanel(store: liveStore)
                    }
                    sectionContent
                }
                .padding(PipSpacing.betweenControls)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(theme.palette.canvas.swiftUIColor)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.studio.root")
        .accessibilityLabel(
            Text("RSI Studio. \(L4Isolation.badge). Isolated predict-only L4 workbench.")
        )
        .accessibilityHint(
            Text("Inspect the five-stage Tier A RSI pipeline, five-stage gate decisions, immutable lineage DAG, external immutable policy and three-split firewall.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
            Text("RSI Studio")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Spacer(minLength: 0)
            Text("L4 · \(RSIStudioRegistration.owningTicket)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel(Text("Disclosure level L4, owned by M9·1"))
        }
    }

    private var statusStrip: some View {
        HStack(spacing: 8) {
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

            Text("Tier A active")
                .foregroundStyle(theme.palette.ink.swiftUIColor)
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
            .accessibilityLabel(Text(detailsExpanded ? "Hide RSI boundary details" : "Show RSI boundary details"))
        }
        .font(PipTypeRole.caption.font(in: theme))
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only engine: zero live desktop input, zero permissions, zero actuation.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11, weight: .semibold))
        .foregroundStyle(.secondary)
        .accessibilityIdentifier("rsi.studio.isolation-banner")
        .accessibilityLabel(Text("Isolation banner: isolated predict-only engine, zero live desktop input."))
    }

    private var boundaryNotice: some View {
        VStack(alignment: .leading, spacing: 3) {
            Label(
                "M9·1 Tier A engine active · immutable policy · 3-split firewall · 5-stage gates",
                systemImage: "checkmark.circle"
            )
            .font(.system(size: 11, weight: .semibold))
            Text(
                "Tier B/C execution, population/crossover search loops, atomic profile pointer promotion and live post-promotion watchdog are M9·2-owned. No pointer swap or live watchdog is performed here."
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.studio.m9-2-boundary-notice")
        .accessibilityLabel(
            Text("M9·1 Tier A engine active. Tier B and C execution, atomic promotion and live watchdog are owned by M9·2.")
        )
    }

    private var sectionTabs: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 16) {
                ForEach(RSIStudioSection.allCases) { section in
                    PipUnderlineTab(
                        section.title,
                        isSelected: selectedSection == section,
                        role: .metadata
                    ) {
                        selectedSection = section
                    }
                    .keyboardShortcut(
                        KeyboardShortcut(
                            KeyEquivalent(Character(String(RSIStudioSection.allCases.firstIndex(of: section).map { $0 + 1 } ?? 1))),
                            modifiers: .command
                        )
                    )
                    .accessibilityIdentifier(section.accessibilityIdentifier)
                    .accessibilityLabel(Text(section.title))
                }
            }
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .pipeline:
            CyclePipelineView(snapshot: pipeline)
        case .gates:
            GateDecisionView(snapshot: gateDecision)
        case .lineage:
            LineageDAGView(snapshot: lineage)
        case .policy:
            PolicyAndFirewallView(snapshot: policyAndFirewall)
        }
    }
}

// MARK: - Shared RSI boundary banner

public struct RSIWorkbenchBoundaryNotice: View {
    public let message: String
    public var identifier: String = "rsi.boundary.notice"

    public init(message: String, identifier: String = "rsi.boundary.notice") {
        self.message = message
        self.identifier = identifier
    }

    public var body: some View {
        Label(message, systemImage: "lock.fill")
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier(identifier)
            .accessibilityLabel(Text(message))
    }
}
