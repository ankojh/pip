// L4 Training & Post-Training Lab container (M8·1).
//
// Self-contained SwiftUI (no native capture, actuator or permission module).
// Hosts dataset curation with the frozen-release split/family firewall, live
// training telemetry, checkpoint lineage and the held-out-validation vs
// M9-gated promotion/rollback boundary.

import SwiftUI

public enum TrainingDisplay {
    /// Deterministic display prefix; real SHA-256 digests come from the engine.
    public static func prefix(_ text: String, length: Int = 12) -> String {
        String(text.prefix(length))
    }

    /// Coarse binary-unit label without locale-dependent formatters.
    public static func mebibytes(_ bytes: Int) -> String {
        let mebibytes = (max(bytes, 0) + 1_048_575) / 1_048_576
        return "\(mebibytes) MiB"
    }

    /// Locale-independent decimal rounding without Foundation formatters.
    public static func decimal(_ value: Double, places: Int = 6) -> String {
        let factor = powersOfTen(places)
        let rounded = (value * factor).rounded() / factor
        return "\(rounded)"
    }

    /// Locale-independent one-decimal display for rates and seconds.
    public static func oneDecimal(_ value: Double) -> String {
        let rounded = (value * 10.0).rounded() / 10.0
        return "\(rounded)"
    }

    private static func powersOfTen(_ places: Int) -> Double {
        var result = 1.0
        for _ in 0..<max(places, 0) {
            result *= 10.0
        }
        return result
    }
}

public enum TrainingLabRegistration {
    public static let owningTicket = "M8·1"
    public static let disclosureLevel = "L4"
    public static let registrationID = "training"
    public static let apiVersion = "m8.1.training.v1"
    public static let baseWeightsImmutable = true
    public static let quantizedBackwardEnabled = false
    public static let heldOutValidationGrantsPromotion = false
    public static let promotionService = "m5.3.AtomicProfilePointerService"
}

public enum TrainingLabSection: String, CaseIterable, Identifiable, Sendable {
    case datasets
    case telemetry
    case checkpoints
    case promotion

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .datasets: return "Datasets & firewall"
        case .telemetry: return "Live telemetry"
        case .checkpoints: return "Checkpoint lineage"
        case .promotion: return "Promotion & rollback"
        }
    }

    public var symbolName: String {
        switch self {
        case .datasets: return "square.stack.3d.up"
        case .telemetry: return "waveform.path.ecg"
        case .checkpoints: return "clock.arrow.circlepath"
        case .promotion: return "checkmark.seal"
        }
    }

    public var accessibilityIdentifier: String {
        "training.section.\(rawValue)"
    }
}

/// Root L4 Training Lab view.
public struct TrainingLabView: View {
    public static let owningTicket = TrainingLabRegistration.owningTicket
    public static let disclosureLevel = TrainingLabRegistration.disclosureLevel

    public let firewall: TrainingSplitFirewallStatus
    public let datasets: [TrainingDatasetCurationItem]
    public let qloraDisabledReason: String
    public let telemetry: [TrainingTelemetryPointSnapshot]
    public let budgets: TrainingBudgetStatus
    public let baseSHA256: String
    public let checkpoints: [TrainingCheckpointLineageItem]
    public let validation: TrainingHeldOutValidationReport
    public let currentPointer: TrainingProfilePointerSnapshot?
    public let pointerHistory: [TrainingProfilePointerSnapshot]
    public let onCurate: (TrainingDatasetKind) -> Void
    public let onPause: () -> Void
    public let onStop: () -> Void
    public let onResume: () -> Void
    public let onPromote: () -> Void
    public let onRollback: () -> Void
    @State private var selectedSection: TrainingLabSection

    // P2·2 live wiring: the shared store comes from `PipChatStore` inside the
    // chat window; the separate L4 window and previews fall back to their own.
    @Environment(\.pipLabsTransport) private var labsTransport
    @Environment(\.pipTrainingStore) private var sharedTrainingStore
    @Environment(\.pipTrainingThreadOptions) private var threadOptions
    @Environment(\.pipAvailableMlxModels) private var fallbackModels
    @Environment(\.pipOnAdapterChanged) private var onAdapterChanged
    @StateObject private var ownTrainingStore: PipTrainingStore

    public init(
        firewall: TrainingSplitFirewallStatus = TrainingSplitFirewallStatus(),
        datasets: [TrainingDatasetCurationItem] = [],
        qloraDisabledReason: String = "quantized backward runtime/device probe unavailable; inference quantization is insufficient",
        telemetry: [TrainingTelemetryPointSnapshot] = [],
        budgets: TrainingBudgetStatus = TrainingBudgetStatus(),
        baseSHA256: String,
        checkpoints: [TrainingCheckpointLineageItem] = [],
        validation: TrainingHeldOutValidationReport = TrainingHeldOutValidationReport(),
        currentPointer: TrainingProfilePointerSnapshot? = nil,
        pointerHistory: [TrainingProfilePointerSnapshot] = [],
        initialSection: TrainingLabSection = .datasets,
        onCurate: @escaping (TrainingDatasetKind) -> Void = { _ in },
        onPause: @escaping () -> Void = {},
        onStop: @escaping () -> Void = {},
        onResume: @escaping () -> Void = {},
        onPromote: @escaping () -> Void = {},
        onRollback: @escaping () -> Void = {},
        trainingStore: PipTrainingStore? = nil
    ) {
        self.firewall = firewall
        self.datasets = datasets
        self.qloraDisabledReason = qloraDisabledReason
        self.telemetry = telemetry
        self.budgets = budgets
        self.baseSHA256 = baseSHA256
        self.checkpoints = checkpoints
        self.validation = validation
        self.currentPointer = currentPointer
        self.pointerHistory = pointerHistory
        self.onCurate = onCurate
        self.onPause = onPause
        self.onStop = onStop
        self.onResume = onResume
        self.onPromote = onPromote
        self.onRollback = onRollback
        _selectedSection = State(initialValue: initialSection)
        _ownTrainingStore = StateObject(wrappedValue: trainingStore ?? PipTrainingStore())
    }

    /// The store that drives the live panels, or nil when only sample
    /// fixtures are available (no daemon transport attached).
    private var liveStore: PipTrainingStore? {
        if let sharedTrainingStore { return sharedTrainingStore }
        return (labsTransport != nil || ownTrainingStore.isConnected) ? ownTrainingStore : nil
    }

    private var transportIdentity: ObjectIdentifier? {
        labsTransport.map { ObjectIdentifier($0) }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            HStack(spacing: 10) {
                TrainingBaseImmutableBadge(baseSHA256: baseSHA256)
                Text("L4 Training Lab · base \(TrainingDisplay.prefix(baseSHA256))…")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
                Text(liveStore == nil ? "Sample fixtures" : "Live daemon")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.lab.provenance")
                    .accessibilityLabel(
                        Text(liveStore == nil ? "Showing sample fixtures; no Pip engine attached" : "Connected to the live Pip engine")
                    )
            }
            TrainingPromotionBoundaryNotice()
            sectionTabs
            Divider()
            PipLabExplainer(lab: "training", section: selectedSection.rawValue)
            sectionContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.lab.root")
        .accessibilityLabel(
            Text("Training Lab. \(L4Isolation.badge). Isolated predict-only research. Read-only base \(TrainingDisplay.prefix(baseSHA256)). Bounded SFT and LoRA training, split firewall, telemetry, checkpoints, held-out validation and gated promotion rollback.")
        )
        .accessibilityHint(
            Text("Curate firewall-checked datasets, inspect live telemetry and lineage, and promote or roll back only through M5·3 AtomicProfilePointerService.")
        )
        .task(id: transportIdentity) {
            guard sharedTrainingStore == nil else { return }
            ownTrainingStore.attachTransport(labsTransport, fallbackModels: fallbackModels)
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Training Lab")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityIdentifier("training.lab.isolation-badge")
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(TrainingLabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M8·1"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only training: zero live desktop input. Base weights stay immutable; updates happen only on cloned M7·2 artifacts or LoRA adapters inside private local storage.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("training.lab.isolation-banner")
        .accessibilityLabel(
            Text("Isolated predict-only training with zero live desktop input and immutable base weights.")
        )
    }

    private var sectionTabs: some View {
        HStack(spacing: 8) {
            ForEach(TrainingLabSection.allCases) { section in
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
        case .datasets:
            DatasetCurationView(
                firewall: firewall,
                datasets: datasets,
                qloraDisabledReason: qloraDisabledReason,
                onCurate: onCurate,
                liveStore: liveStore,
                threadOptions: threadOptions
            )
        case .telemetry:
            TrainingTelemetryView(
                points: telemetry,
                budget: budgets,
                onPause: onPause,
                onStop: onStop,
                onResume: onResume,
                liveStore: liveStore,
                fallbackModels: fallbackModels,
                onTrainingCompleted: onAdapterChanged
            )
        case .checkpoints:
            CheckpointLineageView(
                baseSHA256: baseSHA256,
                checkpoints: checkpoints
            )
        case .promotion:
            PromotionRollbackView(
                validation: validation,
                currentPointer: currentPointer,
                pointerHistory: pointerHistory,
                onPromote: onPromote,
                onRollback: onRollback
            )
        }
    }
}
