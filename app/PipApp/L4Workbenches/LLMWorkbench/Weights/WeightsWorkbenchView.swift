// L4 Weights Workbench container (M7·2).
//
// Self-contained SwiftUI (no native capture, actuator or permission module).
// Hosts read-only base hash badges, storage/memory preflight summaries, clone
// lineage with one-click discard, the permanent promotion-gate notice and the
// inspector, surgical edit, LoRA adapter and model merge panels. Base weights
// are always shown as immutable; every edit/merge happens on cloned artifacts
// and promotion delegates exclusively to M5·3's atomic profile-pointer service.

import SwiftUI

public enum WeightsDisplay {
    /// Deterministic display prefix; real SHA-256 digests come from the engine.
    public static func prefix(_ text: String, length: Int = 12) -> String {
        String(text.prefix(length))
    }

    /// Coarse binary-unit label without locale-dependent formatters.
    public static func mebibytes(_ bytes: Int) -> String {
        let mebibytes = (max(bytes, 0) + 1_048_575) / 1_048_576
        return "\(mebibytes) MiB"
    }
}

public enum WeightsWorkbenchRegistration {
    public static let owningTicket = "M7·2"
    public static let disclosureLevel = "L4"
    public static let registrationID = "weights"
    public static let apiVersion = "m7.2.weights.v1"
    public static let immutableBaseRequired = true
    public static let promotionService = "m5.3.AtomicProfilePointerService"
}

public enum WeightsSection: String, CaseIterable, Identifiable, Sendable {
    case inspector
    case surgicalEdit = "surgical_edit"
    case adapters
    case merge

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .inspector: return "Inspector"
        case .surgicalEdit: return "Surgical edit"
        case .adapters: return "LoRA adapters"
        case .merge: return "Model merge"
        }
    }

    public var symbolName: String {
        switch self {
        case .inspector: return "magnifyingglass"
        case .surgicalEdit: return "scissors"
        case .adapters: return "square.stack.3d.up"
        case .merge: return "arrow.triangle.merge"
        }
    }

    public var accessibilityIdentifier: String {
        "weights.section.\(rawValue)"
    }
}

public struct WeightsBaseArtifactSummary: Identifiable, Equatable, Sendable {
    public let id: String
    public let artifactID: String
    public let baseSHA256: String
    public let artifactHash: String
    public let weightsSHA256: String
    public let operation: String
    public let createdAtMs: Int
    public let lineageDepth: Int

    public init(
        artifactID: String,
        baseSHA256: String,
        artifactHash: String,
        weightsSHA256: String,
        operation: String,
        createdAtMs: Int = 0,
        lineageDepth: Int = 0
    ) {
        self.id = artifactID
        self.artifactID = artifactID
        self.baseSHA256 = baseSHA256
        self.artifactHash = artifactHash
        self.weightsSHA256 = weightsSHA256
        self.operation = operation
        self.createdAtMs = createdAtMs
        self.lineageDepth = lineageDepth
    }

    public var shortBaseSHA: String { WeightsDisplay.prefix(baseSHA256) }
    public var shortWeightsSHA: String { WeightsDisplay.prefix(weightsSHA256) }
    public var shortArtifactHash: String { WeightsDisplay.prefix(artifactHash) }
}

public struct WeightsPreflightSummary: Equatable, Sendable {
    public let profileID: String
    public let plannedPeakBytes: Int
    public let measuredPeakBytes: Int
    public let plannedDiskBytes: Int
    public let measuredDiskBytes: Int
    public let weightsBytes: Int
    public let temporariesBytes: Int
    public let diskQuotaBytes: Int
    public let withinPlan: Bool
    public let withinStopReserve: Bool
    public let diskWithinQuota: Bool

    public init(
        profileID: String = "research-default",
        plannedPeakBytes: Int = 0,
        measuredPeakBytes: Int = 0,
        plannedDiskBytes: Int = 0,
        measuredDiskBytes: Int = 0,
        weightsBytes: Int = 0,
        temporariesBytes: Int = 0,
        diskQuotaBytes: Int = 0,
        withinPlan: Bool = true,
        withinStopReserve: Bool = true,
        diskWithinQuota: Bool = true
    ) {
        self.profileID = profileID
        self.plannedPeakBytes = plannedPeakBytes
        self.measuredPeakBytes = measuredPeakBytes
        self.plannedDiskBytes = plannedDiskBytes
        self.measuredDiskBytes = measuredDiskBytes
        self.weightsBytes = weightsBytes
        self.temporariesBytes = temporariesBytes
        self.diskQuotaBytes = diskQuotaBytes
        self.withinPlan = withinPlan
        self.withinStopReserve = withinStopReserve
        self.diskWithinQuota = diskWithinQuota
    }

    public var plannedPeakLabel: String { WeightsDisplay.mebibytes(plannedPeakBytes) }
    public var measuredPeakLabel: String { WeightsDisplay.mebibytes(measuredPeakBytes) }
    public var plannedDiskLabel: String { WeightsDisplay.mebibytes(plannedDiskBytes) }
    public var measuredDiskLabel: String { WeightsDisplay.mebibytes(measuredDiskBytes) }
    public var weightsLabel: String { WeightsDisplay.mebibytes(weightsBytes) }
    public var temporariesLabel: String { WeightsDisplay.mebibytes(temporariesBytes) }
    public var quotaLabel: String { WeightsDisplay.mebibytes(diskQuotaBytes) }
    public var passesAllCaps: Bool {
        withinPlan && withinStopReserve && diskWithinQuota
    }
}

public struct WeightsLineageNode: Identifiable, Equatable, Sendable {
    public let id: String
    public let operation: String
    public let weightsSHA256: String
    public let artifactKind: String

    public init(
        artifactID: String,
        operation: String,
        weightsSHA256: String,
        artifactKind: String
    ) {
        self.id = artifactID
        self.operation = operation
        self.weightsSHA256 = weightsSHA256
        self.artifactKind = artifactKind
    }

    public var shortHash: String { WeightsDisplay.prefix(weightsSHA256) }
}

public struct WeightsCloneLineageItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let baseSHA256: String
    public let weightsSHA256: String
    public let operation: String
    public let createdAtMs: Int
    public let parentChain: [WeightsLineageNode]
    public let isBase: Bool
    public let discardable: Bool

    public init(
        artifactID: String,
        baseSHA256: String,
        weightsSHA256: String,
        operation: String,
        createdAtMs: Int = 0,
        parentChain: [WeightsLineageNode] = [],
        isBase: Bool = false
    ) {
        self.id = artifactID
        self.baseSHA256 = baseSHA256
        self.weightsSHA256 = weightsSHA256
        self.operation = operation
        self.createdAtMs = createdAtMs
        self.parentChain = parentChain
        self.isBase = isBase
        self.discardable = !isBase
    }

    public var lineageDepth: Int { parentChain.count }
    public var shortWeightsSHA: String { WeightsDisplay.prefix(weightsSHA256) }
    public var chainSummary: String {
        if parentChain.isEmpty { return "root base \(WeightsDisplay.prefix(baseSHA256))" }
        return parentChain.map { "\($0.id) [\($0.shortHash)]" }.joined(separator: " → ")
    }
}

public struct WeightsReadOnlyHashBadge: View {
    public let label: String
    public let hash: String
    public let identifier: String

    public init(label: String = "Read-only base", hash: String, identifier: String) {
        self.label = label
        self.hash = hash
        self.identifier = identifier
    }

    public var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "lock.fill")
                .accessibilityHidden(true)
            Text(label)
                .font(.system(size: 10, weight: .semibold))
            Text("SHA-256 \(WeightsDisplay.prefix(hash))…")
                .font(.system(size: 10, design: .monospaced))
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 3)
        .background(Capsule().fill(Color.accentColor.opacity(0.12)))
        .accessibilityIdentifier(identifier)
        .accessibilityLabel(
            Text("\(label) weights SHA-256 \(hash). Immutable and verified read-only.")
        )
    }
}

public struct WeightsPreflightSummaryView: View {
    public let summary: WeightsPreflightSummary

    public init(summary: WeightsPreflightSummary) {
        self.summary = summary
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Storage & memory preflight")
                .font(.system(size: 12, weight: .semibold))
            HStack(spacing: 12) {
                Text("Planned peak \(summary.plannedPeakLabel)")
                Text("Measured peak \(summary.measuredPeakLabel)")
                Text("Plan \(summary.withinPlan ? "OK" : "exceeded")")
                Text("Stop reserve \(summary.withinStopReserve ? "OK" : "breached")")
            }
            .font(.system(size: 10, design: .monospaced))
            HStack(spacing: 12) {
                Text("Planned disk \(summary.plannedDiskLabel)")
                Text("Measured disk \(summary.measuredDiskLabel)")
                Text("Quota \(summary.quotaLabel)")
                Text("Weights \(summary.weightsLabel)")
                Text("Temporaries \(summary.temporariesLabel)")
            }
            .font(.system(size: 10, design: .monospaced))
            Text("Profile \(summary.profileID)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("weights.preflight.summary")
        .accessibilityLabel(
            Text(
                "Storage and memory preflight for \(summary.profileID). "
                    + "Planned peak \(summary.plannedPeakLabel), measured peak "
                    + "\(summary.measuredPeakLabel), planned disk \(summary.plannedDiskLabel), "
                    + "measured disk \(summary.measuredDiskLabel), quota \(summary.quotaLabel). "
                    + (summary.passesAllCaps ? "All caps satisfied." : "A resource cap is not satisfied.")
            )
        )
    }
}

public struct WeightsCloneLineageView: View {
    public let clones: [WeightsCloneLineageItem]
    public let onDiscard: (String) -> Void

    public init(
        clones: [WeightsCloneLineageItem],
        onDiscard: @escaping (String) -> Void
    ) {
        self.clones = clones
        self.onDiscard = onDiscard
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Clone lineage")
                .font(.system(size: 12, weight: .semibold))
            if clones.isEmpty {
                Text("No disposable clones. Base checkpoint stays read-only.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            ForEach(clones) { clone in
                HStack(spacing: 8) {
                    VStack(alignment: .leading, spacing: 2) {
                        Text("\(clone.id) · \(clone.operation)")
                            .font(.system(size: 11, weight: .medium))
                        Text("lineage \(clone.chainSummary) · weights \(clone.shortWeightsSHA)…")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                    if clone.isBase {
                        Text("Read-only base")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                    } else {
                        Button("Discard clone") {
                            onDiscard(clone.id)
                        }
                        .buttonStyle(.plain)
                        .disabled(!clone.discardable)
                        .accessibilityIdentifier("weights.lineage.discard.\(clone.id)")
                        .accessibilityLabel(Text("Discard cloned artifact \(clone.id)"))
                        .accessibilityHint(
                            Text("Removes the cloned weights and verifies restored base forward parity.")
                        )
                    }
                }
                .padding(.vertical, 2)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weights.lineage.list")
        .accessibilityLabel(Text("Clone lineage with read-only bases and discard buttons"))
    }
}

public struct WeightsPromotionGateNotice: View {
    public init() {}

    public var body: some View {
        Label(
            "Promotion gate: no automatic live-profile changes. Promoting a clone requires the M5·3 AtomicProfilePointerService after explicit M9 release gates and manual sign-off.",
            systemImage: "checkmark.seal"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("weights.promotion.notice")
        .accessibilityLabel(
            Text("Promotion gate notice. No automatic profile mutation; promotion only through M5·3 AtomicProfilePointerService.")
        )
    }
}

/// Root L4 Weights Workbench view.
public struct WeightsWorkbenchView: View {
    public static let owningTicket = WeightsWorkbenchRegistration.owningTicket
    public static let disclosureLevel = WeightsWorkbenchRegistration.disclosureLevel

    public let base: WeightsBaseArtifactSummary
    public let preflight: WeightsPreflightSummary
    public let clones: [WeightsCloneLineageItem]
    public let onDiscard: (String) -> Void
    @State private var selectedSection: WeightsSection

    public init(
        base: WeightsBaseArtifactSummary,
        preflight: WeightsPreflightSummary,
        clones: [WeightsCloneLineageItem] = [],
        initialSection: WeightsSection = .inspector,
        onDiscard: @escaping (String) -> Void = { _ in }
    ) {
        self.base = base
        self.preflight = preflight
        self.clones = clones
        self.onDiscard = onDiscard
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            HStack(spacing: 10) {
                WeightsReadOnlyHashBadge(
                    hash: base.baseSHA256,
                    identifier: "weights.base.badge"
                )
                Text("Artifact \(base.artifactID) · operation \(base.operation) · weights \(base.shortWeightsSHA)…")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            WeightsPreflightSummaryView(summary: preflight)
            WeightsCloneLineageView(clones: clones, onDiscard: onDiscard)
            WeightsPromotionGateNotice()
            sectionTabs
            Divider()
            PipLabExplainer(lab: "weights", section: selectedSection.rawValue)
            sectionContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weights.workbench.root")
        .accessibilityLabel(
            Text("Weights Workbench. \(L4Isolation.badge). Read-only base \(base.shortBaseSHA). Cloned weight surgery, LoRA adapters and model merging.")
        )
        .accessibilityHint(
            Text("Inspect tensors, edit clones, manage adapters or merge checkpoints. Promotion stays gated by M5·3.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Weights")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(WeightsWorkbenchRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M7·2"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only research: zero live desktop input. Base weights are immutable; edits, LoRA bakes and merges write to disposable cloned checkpoints only.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("weights.isolation.banner")
        .accessibilityLabel(
            Text("Isolated predict-only research with zero live desktop input and immutable base weights.")
        )
    }

    private var sectionTabs: some View {
        HStack(spacing: 8) {
            ForEach(WeightsSection.allCases) { section in
                Button {
                    selectedSection = section
                } label: {
                    Label(section.title, systemImage: section.symbolName)
                        .font(.system(size: 11, weight: .medium))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(section.accessibilityIdentifier)
                .accessibilityLabel(Text("Show \(section.title) panel"))
            }
            Spacer()
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .inspector:
            WeightInspectorView(
                baseSHA256: base.baseSHA256,
                weightsSHA256: base.weightsSHA256
            )
        case .surgicalEdit:
            SurgicalEditView(baseSHA256: base.baseSHA256)
        case .adapters:
            LoRAAdapterManagerView(baseSHA256: base.baseSHA256)
        case .merge:
            ModelMergeView(baseSHA256: base.baseSHA256)
        }
    }
}
