// Pip · Labs, inside the main window and tied to the selected chat.
//
// Hosts the registered L4 research workbenches in a calm single-bar layout:
// plain lab names with a one-line "what this is for", a "For: <chat>" chip
// whose popover holds the same live chat controls as Details → Settings (so
// tuning here changes the chat's next reply), and the runtime / memory
// telemetry folded behind an info button. Chat stays beside the lab in a
// compact rail, and `PipChatStore.bindLabsToSelectedChat()` seeds the labs
// from the conversation (latest reply → Internals, chat → Training).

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

// MARK: - Plain lab names (unit-tested)

public extension L4WorkbenchTab {
    /// Everyday name shown in the Labs tab bar.
    var friendlyTitle: String {
        switch self {
        case .llm: return "Model"
        case .reasoning: return "Thinking"
        case .agent: return "Actions & memory"
        case .compare: return "Compare"
        case .rsi: return "Self-improve"
        }
    }

    /// One line on what the lab is for, in terms of the chat.
    var friendlySummary: String {
        switch self {
        case .llm:
            return "Look inside the model on this chat's last message, tune how it picks words, and train it on your chats."
        case .reasoning:
            return "Study how the model reasons: edit its scratchpad, budget its search and inspect traces."
        case .agent:
            return "See how Pip plans and uses actions, what it remembers, and what it looks up in your documents."
        case .compare:
            return "Ask the same thing with different setups side by side, then keep the one that answers best."
        case .rsi:
            return "Try improvements safely on copies of the model, with checks and one-click rollback."
        }
    }
}

// MARK: - View

struct PipInlineLabsView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let registry: L4WorkbenchRegistry?
    @State private var showsChatControls = false
    @State private var showsRuntime = false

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
            labSummary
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
        .onChange(of: store.selectedThreadId) { _, _ in
            store.bindLabsToSelectedChat()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Labs, \(activeTab.friendlyTitle)")
    }

    private var labSummary: some View {
        Text(activeTab.friendlySummary)
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.horizontal, PipSpacing.betweenControls)
            .padding(.top, 2)
            .padding(.bottom, 8)
    }

    private var chatChip: some View {
        Button {
            showsChatControls.toggle()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "bubble.left")
                    .font(.system(size: 10))
                    .accessibilityHidden(true)
                Text("For: \(store.selectedThread?.thread.title ?? "no chat yet")")
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                    .lineLimit(1)
                    .frame(maxWidth: 180, alignment: .leading)
                Image(systemName: "chevron.down")
                    .font(.system(size: 8, weight: .bold))
                    .accessibilityHidden(true)
            }
            .foregroundStyle(theme.palette.ink.swiftUIColor)
            .padding(.horizontal, 9)
            .padding(.vertical, 4)
            .background(Capsule().fill(theme.palette.panel.swiftUIColor))
            .overlay(Capsule().stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1))
        }
        .buttonStyle(.plain)
        .help("The labs work on this chat. Click to change its settings live.")
        .accessibilityLabel("Chat controls for \(store.selectedThread?.thread.title ?? "no chat")")
        .popover(isPresented: $showsChatControls, arrowEdge: .bottom) {
            ScrollView {
                VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
                    ChatSectionHeader(
                        title: store.selectedThread?.thread.title ?? "No chat selected",
                        subtitle: "Changes apply to this chat's next reply."
                    )
                    contextLine
                    ChatLiveSettingsSection(store: store, showsHeader: false)
                }
                .padding(PipSpacing.betweenControls)
            }
            .frame(width: 340)
            .frame(maxHeight: 560)
            .background(theme.palette.panel.swiftUIColor)
        }
    }

    private var contextLine: some View {
        let budget = store.contextBudget
        return Button {
            showsChatControls = false
            store.selectInspectorTab(.context)
        } label: {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text("What Pip sees")
                        .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Spacer()
                    Text(ChatContextComposition.headline(budget))
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                ChatContextGauge(fraction: budget.fraction, height: 4)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Open the full breakdown in Details → Context")
    }

    private var runtimeButton: some View {
        Button {
            showsRuntime.toggle()
        } label: {
            Image(systemName: "info.circle")
                .font(.system(size: 12))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .buttonStyle(.borderless)
        .help("What the labs are running on")
        .accessibilityLabel("Labs runtime details")
        .popover(isPresented: $showsRuntime, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 10) {
                Text("Running on")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                PipLabsStatusBadges(
                    capabilities: store.labsCapabilities,
                    memory: store.labsMemory,
                    fallbackProvenance: .sampleFixture
                ) {
                    Task { await store.refreshLabsTelemetry() }
                }
                Text(
                    PipLabsHeaderTelemetry.resolve(
                        capabilities: store.labsCapabilities,
                        memory: store.labsMemory
                    ).capabilityDetail
                )
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
                Label(L4Isolation.badge, systemImage: "shield.lefthalf.filled")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(PipSpacing.betweenControls)
            .frame(width: 320)
            .background(theme.palette.panel.swiftUIColor)
        }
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
            .help("Back to the chat (⌘⇧L)")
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
                chatChip
                runtimeButton

                Button {
                    store.toggleLabsChatRail()
                } label: {
                    Image(systemName: "sidebar.right")
                        .font(.system(size: 12))
                        .foregroundStyle(
                            store.isLabsChatRailVisible
                                ? theme.palette.ink.swiftUIColor
                                : theme.palette.muted.swiftUIColor
                        )
                }
                .buttonStyle(.borderless)
                .help(store.isLabsChatRailVisible ? "Hide the chat" : "Show the chat")
                .accessibilityLabel(
                    store.isLabsChatRailVisible ? "Hide Chat Companion" : "Show Chat Companion"
                )
            }
        }
        .padding(.horizontal, PipSpacing.betweenControls)
        .padding(.top, 6)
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
        .help(tab.friendlySummary)
        .accessibilityLabel("\(tab.friendlyTitle) lab\(isSelected ? ", selected" : "")")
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
                Text("Labs aren't available here")
                    .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text("Open Pip normally to load the labs.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func shortTitle(for tab: L4WorkbenchTab) -> String {
        tab.friendlyTitle
    }
}
