// Pip v2 · In-window Deep Labs studio surface.
//
// Hosts the registered L4 research workbenches directly inside the main Pip
// window in a calm, single-bar editorial layout while chat recedes into a
// compact companion rail on the right.

import SwiftUI

// MARK: - Pure layout sizing (unit-tested)

public enum PipLabsLayoutMetrics {
    public static let minChatRailWidth: CGFloat = 260
    public static let defaultChatRailWidth: CGFloat = 300
    public static let maxChatRailWidth: CGFloat = 420
    public static let minLabsWidth: CGFloat = 480

    public static func clampedChatRailWidth(_ width: CGFloat) -> CGFloat {
        min(maxChatRailWidth, max(minChatRailWidth, width))
    }

    public static func clampedChatRailWidth(_ width: CGFloat, availableWidth: CGFloat) -> CGFloat {
        let maxFit = max(minChatRailWidth, availableWidth - minLabsWidth)
        return min(min(maxChatRailWidth, maxFit), max(minChatRailWidth, width))
    }
}

// MARK: - Pure header telemetry model (unit-tested)

/// Derived provenance, capability and Metal memory summary displayed in both
/// `PipInlineLabsView` and `L4WorkbenchRootView`.
public struct PipLabsHeaderTelemetry: Equatable, Sendable {
    public let provenance: LabProvenanceKind
    public let provenanceLabel: String
    public let capabilitySummary: String
    public let capabilityDetail: String
    public let memoryFraction: Double?
    public let memoryLabel: String
    public let memoryDetail: String
    public let isMemoryHigh: Bool
    public let isLiveDaemon: Bool

    public init(
        provenance: LabProvenanceKind,
        provenanceLabel: String,
        capabilitySummary: String,
        capabilityDetail: String,
        memoryFraction: Double?,
        memoryLabel: String,
        memoryDetail: String,
        isMemoryHigh: Bool,
        isLiveDaemon: Bool
    ) {
        self.provenance = provenance
        self.provenanceLabel = provenanceLabel
        self.capabilitySummary = capabilitySummary
        self.capabilityDetail = capabilityDetail
        self.memoryFraction = memoryFraction
        self.memoryLabel = memoryLabel
        self.memoryDetail = memoryDetail
        self.isMemoryHigh = isMemoryHigh
        self.isLiveDaemon = isLiveDaemon
    }

    public static func resolve(
        capabilities: LabCapabilities?,
        memory: LabMemoryStatus?,
        fallbackProvenance: LabProvenanceKind = .sampleFixture
    ) -> PipLabsHeaderTelemetry {
        let provenance = capabilities?.provenance ?? fallbackProvenance
        let provenanceLabel = provenance.label
        let isLiveDaemon = capabilities != nil

        let capabilitySummary: String
        let capabilityDetail: String
        if let capabilities {
            var enabled: [String] = []
            if capabilities.whiteboxSupported { enabled.append("White-box") }
            if capabilities.loraSupported { enabled.append("LoRA") }
            if capabilities.dpoSupported { enabled.append("DPO") }
            if capabilities.grpoSupported { enabled.append("GRPO") }

            if !enabled.isEmpty {
                capabilitySummary = enabled.joined(separator: " · ")
            } else if provenance == .numpyReference {
                capabilitySummary = "CPU Reference"
            } else if provenance == .sampleFixture {
                capabilitySummary = "Sample Preview"
            } else {
                capabilitySummary = "Black-box"
            }

            var lines: [String] = [provenance.shortDetail]
            let modelText = capabilities.loadedMlxModel ?? capabilities.activeModel
            if !modelText.isEmpty {
                lines.append("Model: \(modelText)")
            }
            if !enabled.isEmpty {
                lines.append("Capabilities: \(enabled.joined(separator: ", "))")
            }
            if let reason = capabilities.primaryUnavailableReason {
                lines.append(reason)
            }
            capabilityDetail = lines.joined(separator: "\n")
        } else {
            capabilitySummary = provenance == .numpyReference ? "CPU Reference" : "Offline"
            capabilityDetail = provenance.shortDetail
        }

        let memoryFraction: Double?
        let memoryLabel: String
        let memoryDetail: String
        let isMemoryHigh: Bool
        if let memory {
            let clamped = memory.clampedUsageFraction
            memoryFraction = clamped
            memoryLabel = memory.compactLabel
            memoryDetail = memory.detailedTooltip
            isMemoryHigh = clamped >= 0.85
        } else {
            memoryFraction = nil
            memoryLabel = "Memory —"
            memoryDetail = "Metal unified memory telemetry unavailable (daemon offline or previewing)."
            isMemoryHigh = false
        }

        return PipLabsHeaderTelemetry(
            provenance: provenance,
            provenanceLabel: provenanceLabel,
            capabilitySummary: capabilitySummary,
            capabilityDetail: capabilityDetail,
            memoryFraction: memoryFraction,
            memoryLabel: memoryLabel,
            memoryDetail: memoryDetail,
            isMemoryHigh: isMemoryHigh,
            isLiveDaemon: isLiveDaemon
        )
    }
}

// MARK: - Quiet monochrome provenance & Metal memory indicator

/// Compact provenance pill and real Metal memory bar shared by
/// `PipInlineLabsView` and `L4WorkbenchRootView`.
public struct PipLabsStatusBadges: View {
    @Environment(\.pipTheme) private var theme

    private let capabilities: LabCapabilities?
    private let memory: LabMemoryStatus?
    private let fallbackProvenance: LabProvenanceKind
    private let onRefresh: (() -> Void)?

    public init(
        capabilities: LabCapabilities?,
        memory: LabMemoryStatus?,
        fallbackProvenance: LabProvenanceKind = .sampleFixture,
        onRefresh: (() -> Void)? = nil
    ) {
        self.capabilities = capabilities
        self.memory = memory
        self.fallbackProvenance = fallbackProvenance
        self.onRefresh = onRefresh
    }

    private var telemetry: PipLabsHeaderTelemetry {
        PipLabsHeaderTelemetry.resolve(
            capabilities: capabilities,
            memory: memory,
            fallbackProvenance: fallbackProvenance
        )
    }

    private var provenanceDotColor: Color {
        switch telemetry.provenance {
        case .liveMLX:
            return theme.palette.success.swiftUIColor
        case .liveOllama:
            return theme.palette.accent.swiftUIColor
        case .numpyReference, .sampleFixture:
            return theme.palette.muted.swiftUIColor
        }
    }

    public var body: some View {
        HStack(spacing: 8) {
            provenanceBadge
            memoryBadge
        }
    }

    private var provenanceBadge: some View {
        HStack(spacing: 5) {
            Circle()
                .fill(provenanceDotColor)
                .frame(width: 6, height: 6)
                .accessibilityHidden(true)
            Image(systemName: telemetry.provenance.symbolName)
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text(telemetry.provenanceLabel)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(
                    telemetry.provenance == .liveMLX
                        ? theme.palette.ink.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
                .lineLimit(1)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(
            Capsule()
                .fill(theme.palette.panel.swiftUIColor)
        )
        .overlay(
            Capsule()
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .help(telemetry.capabilityDetail)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(
            "Runtime provenance: \(telemetry.provenanceLabel), \(telemetry.capabilitySummary)"
        )
        .accessibilityHint(telemetry.capabilityDetail)
    }

    @ViewBuilder
    private var memoryBadge: some View {
        let trackWidth: CGFloat = 48
        let fillWidth: CGFloat = trackWidth * CGFloat(telemetry.memoryFraction ?? 0)
        let content = HStack(spacing: 6) {
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(theme.palette.hairline.swiftUIColor)
                    .frame(width: trackWidth, height: 5)
                if fillWidth > 0 {
                    Capsule()
                        .fill(
                            telemetry.isMemoryHigh
                                ? theme.palette.warning.swiftUIColor
                                : theme.palette.ink.swiftUIColor.opacity(0.65)
                        )
                        .frame(width: max(3, fillWidth), height: 5)
                }
            }
            .accessibilityHidden(true)

            Text(telemetry.memoryLabel)
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(
                    telemetry.isMemoryHigh
                        ? theme.palette.warning.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
                .lineLimit(1)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(
            Capsule()
                .fill(theme.palette.panel.swiftUIColor)
        )
        .overlay(
            Capsule()
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .help(telemetry.memoryDetail)

        if let onRefresh {
            Button(action: onRefresh) {
                content
            }
            .buttonStyle(.plain)
            .accessibilityElement(children: .combine)
            .accessibilityLabel("Metal unified memory: \(telemetry.memoryLabel)")
            .accessibilityValue(
                telemetry.memoryFraction.map { "\(Int(($0 * 100).rounded())) percent used" }
                    ?? "Unavailable"
            )
            .accessibilityHint("Refresh memory and capability telemetry")
        } else {
            content
                .accessibilityElement(children: .combine)
                .accessibilityLabel("Metal unified memory: \(telemetry.memoryLabel)")
                .accessibilityValue(
                    telemetry.memoryFraction.map { "\(Int(($0 * 100).rounded())) percent used" }
                        ?? "Unavailable"
                )
        }
    }
}

// MARK: - View

struct PipInlineLabsView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let registry: L4WorkbenchRegistry?

    init(store: PipChatStore, registry: L4WorkbenchRegistry?) {
        self.store = store
        self.registry = registry
    }

    private var activeTab: L4WorkbenchTab {
        store.activeLabsTab ?? .llm
    }

    var body: some View {
        VStack(spacing: 0) {
            studioHeader
            PipHairline(.horizontal)
            labContent
                .environment(\.pipLabsTransport, store.labsTransport)
                .environment(\.pipChatThreads, store.threads)
                .environment(
                    \.pipTrainingThreadOptions,
                    store.threads.map { thread in
                        PipTrainingThreadOption(
                            id: thread.id,
                            title: thread.title,
                            turnCount: thread.turnCount
                        )
                    }
                )
                .environment(\.pipAvailableMlxModels, store.availableModels)
                .environment(\.pipTrainingStore, store.trainingStore)
                .environment(\.pipAdapterStore, store.adapterStore)
                .environment(\.pipInternalsStore, store.internalsStore)
                .environment(\.pipInternalsInspectSequence, store.internalsStore.inspectSequence)
                .environment(\.pipDPOStore, store.dpoStore)
                .environment(\.pipGRPOStore, store.grpoStore)
                .environment(\.pipComparePromotionStore, store.comparePromotionStore)
                .environment(\.pipOnAdapterChanged, {
                    Task {
                        await store.adapterStore.refresh()
                        await store.refreshConfigAndTools()
                        await store.refreshModels()
                    }
                })
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .clipped()
        }
        .background(theme.palette.canvas.swiftUIColor)
        .task(id: store.activeLabsTab) {
            await store.refreshLabsTelemetry()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Deep Labs workspace, \(activeTab.title)")
    }

    // MARK: Unified studio header

    private var studioHeader: some View {
        HStack(spacing: PipSpacing.betweenControls) {
            Button {
                store.closeLabs()
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "chevron.left")
                        .font(.system(size: 11, weight: .semibold))
                        .accessibilityHidden(true)
                    Text("Back")
                        .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                        .lineLimit(1)
                }
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .padding(.vertical, 5)
            }
            .buttonStyle(.plain)
            .help("Return to full Chat workspace (⌘⇧L)")
            .accessibilityLabel("Back to Chat")

            PipHairline(.vertical)
                .frame(height: 16)

            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 14) {
                    ForEach(L4WorkbenchTab.allCases) { tab in
                        labTabButton(tab)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)

            HStack(spacing: 10) {
                PipLabsStatusBadges(
                    capabilities: store.labsCapabilities,
                    memory: store.labsMemory,
                    fallbackProvenance: .sampleFixture
                ) {
                    Task {
                        await store.refreshLabsTelemetry()
                    }
                }

                Image(systemName: "shield.lefthalf.filled")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .help(L4Isolation.badge)
                    .accessibilityLabel(L4Isolation.badge)

                Button {
                    store.toggleLabsChatRail()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "sidebar.right")
                            .font(.system(size: 12))
                            .accessibilityHidden(true)
                        Text("Companion")
                            .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                            .lineLimit(1)
                    }
                    .foregroundStyle(
                        store.isLabsChatRailVisible
                            ? theme.palette.ink.swiftUIColor
                            : theme.palette.muted.swiftUIColor
                    )
                    .padding(.horizontal, 8)
                    .padding(.vertical, 4)
                    .background(
                        RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                            .fill(
                                store.isLabsChatRailVisible
                                    ? theme.palette.panel.swiftUIColor
                                    : Color.clear
                            )
                    )
                }
                .buttonStyle(.plain)
                .help(store.isLabsChatRailVisible ? "Hide Chat Companion" : "Show Chat Companion")
                .accessibilityLabel(
                    store.isLabsChatRailVisible ? "Hide Chat Companion" : "Show Chat Companion"
                )
            }
        }
        .padding(.horizontal, PipSpacing.betweenControls)
        .padding(.top, 4)
        .background(theme.palette.canvas.swiftUIColor)
    }

    private func labTabButton(_ tab: L4WorkbenchTab) -> some View {
        let isSelected = activeTab == tab
        let registered = registry?.isRegistered(tab) ?? false
        return PipUnderlineTab(
            shortTitle(for: tab),
            isSelected: isSelected,
            role: .metadata,
            trailingSymbol: (!registered && registry != nil) ? "lock.slash" : nil
        ) {
            store.openLabs(tab)
        }
        .accessibilityLabel("\(tab.title) lab\(isSelected ? ", selected" : "")")
    }

    @ViewBuilder
    private var labContent: some View {
        if let registry {
            switch registry.resolve(activeTab) {
            case .registered(let view):
                view
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            case .unavailable(let notice):
                L4UnavailableWorkbenchView(tabNotice: notice)
                    .padding(PipSpacing.betweenControls)
            }
        } else {
            VStack(spacing: PipSpacing.withinGroup) {
                Image(systemName: "flask")
                    .font(.system(size: 26))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Labs registry is not attached")
                    .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text("Launch Pip normally to load the registered research workbenches.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func shortTitle(for tab: L4WorkbenchTab) -> String {
        switch tab {
        case .llm: return "LLM"
        case .reasoning: return "Reasoning"
        case .agent: return "Agent"
        case .compare: return "Compare"
        case .rsi: return "RSI"
        }
    }
}
