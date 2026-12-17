// Dataset curation and zero-leakage split/template-family firewall panel (M8·1).

import SwiftUI

public enum TrainingDatasetKind: String, CaseIterable, Identifiable, Sendable {
    case sft = "sft"
    case preferenceDPO = "preference_dpo"
    case verifiableRewardGRPO = "verifiable_reward_grpo"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .sft: return "SFT examples"
        case .preferenceDPO: return "Preference pairs (DPO)"
        case .verifiableRewardGRPO: return "Verifiable reward prompts (GRPO)"
        }
    }
}

public struct TrainingSplitFirewallStatus: Equatable, Sendable {
    public let frozenManifestID: String
    public let passed: Bool
    public let checkedCount: Int
    public let exactSampleOverlaps: Int
    public let taskIDOverlaps: Int
    public let provenanceLineageOverlaps: Int
    public let templateFamilyOverlaps: Int

    public init(
        frozenManifestID: String = "",
        passed: Bool = true,
        checkedCount: Int = 0,
        exactSampleOverlaps: Int = 0,
        taskIDOverlaps: Int = 0,
        provenanceLineageOverlaps: Int = 0,
        templateFamilyOverlaps: Int = 0
    ) {
        self.frozenManifestID = frozenManifestID
        self.passed = passed
        self.checkedCount = checkedCount
        self.exactSampleOverlaps = exactSampleOverlaps
        self.taskIDOverlaps = taskIDOverlaps
        self.provenanceLineageOverlaps = provenanceLineageOverlaps
        self.templateFamilyOverlaps = templateFamilyOverlaps
    }

    public var blockedOverlapCount: Int {
        exactSampleOverlaps + taskIDOverlaps + provenanceLineageOverlaps + templateFamilyOverlaps
    }

    public var summary: String {
        if passed && blockedOverlapCount == 0 {
            return "Zero-leakage firewall passed across \(checkedCount) item(s)"
        }
        return "Frozen held-out release overlap blocked (\(blockedOverlapCount))"
    }
}

public struct TrainingDatasetCurationItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let kind: TrainingDatasetKind
    public let version: Int
    public let exampleCount: Int
    public let payloadSHA256: String
    public let redactionCount: Int
    public let firewallPassed: Bool

    public init(
        datasetID: String,
        kind: TrainingDatasetKind,
        version: Int = 1,
        exampleCount: Int,
        payloadSHA256: String,
        redactionCount: Int = 0,
        firewallPassed: Bool = true
    ) {
        self.id = datasetID
        self.kind = kind
        self.version = version
        self.exampleCount = exampleCount
        self.payloadSHA256 = payloadSHA256
        self.redactionCount = redactionCount
        self.firewallPassed = firewallPassed
    }

    public var shortSHA: String { TrainingDisplay.prefix(payloadSHA256) }
}

public struct TrainingQLoRAGateNotice: View {
    public let reason: String

    public init(reason: String) {
        self.reason = reason
    }

    public var body: some View {
        Label(
            "QLoRA disabled: \(reason). Inference-only quantization is insufficient; quantized backward requires an actual compatible runtime/device probe.",
            systemImage: "exclamationmark.triangle"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("training.datasets.qlora-gate")
        .accessibilityLabel(
            Text("QLoRA disabled. \(reason). Quantized backward remains disabled until a compatible runtime device probe succeeds.")
        )
    }
}

public struct DatasetCurationView: View {
    public let firewall: TrainingSplitFirewallStatus
    public let datasets: [TrainingDatasetCurationItem]
    public let qloraDisabledReason: String
    public let onCurate: (TrainingDatasetKind) -> Void
    /// P2·2: when non-nil the panel drives real `/v1/labs/datasets/*` curation.
    public let liveStore: PipTrainingStore?
    /// Pip chat threads offered for SFT export (empty outside the chat window).
    public let threadOptions: [PipTrainingThreadOption]

    public init(
        firewall: TrainingSplitFirewallStatus = TrainingSplitFirewallStatus(),
        datasets: [TrainingDatasetCurationItem] = [],
        qloraDisabledReason: String = "quantized backward runtime/device probe unavailable",
        onCurate: @escaping (TrainingDatasetKind) -> Void = { _ in },
        liveStore: PipTrainingStore? = nil,
        threadOptions: [PipTrainingThreadOption] = []
    ) {
        self.firewall = firewall
        self.datasets = datasets
        self.qloraDisabledReason = qloraDisabledReason
        self.onCurate = onCurate
        self.liveStore = liveStore
        self.threadOptions = threadOptions
    }

    public var body: some View {
        Group {
            if let liveStore {
                LiveCurationPanel(store: liveStore, threadOptions: threadOptions)
            } else {
                sampleBody
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.datasets.root")
        .accessibilityLabel(
            Text("Dataset curation and split firewall. \(L4Isolation.badge). Isolated predict-only curation; frozen held-out release overlap is rejected automatically.")
        )
        .accessibilityHint(
            Text("Curate SFT, preference pair or verifiable reward datasets after redaction and firewall checks.")
        )
    }

    /// Offline M8·1 reference panel (sample fixtures, no daemon attached).
    private var sampleBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Dataset curation & split firewall")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text(firewall.passed ? "Firewall OK" : "Blocked")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(firewall.passed ? Color.accentColor : Color.red)
            }
            Text("Curates approved, redacted run traces or synthetic trajectories into versioned, content-hashed private local datasets. The M0·2 frozen_release held-out split is blocked across exact sample content hash, task_id, provenance lineage hash and template/task family (same-template/different-seed leaks included).")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.datasets.firewall-note")
            VStack(alignment: .leading, spacing: 3) {
                Text("Split firewall status")
                    .font(.system(size: 12, weight: .semibold))
                Text("frozen_split=frozen_release manifest=\(firewall.frozenManifestID)")
                    .font(.system(size: 10, design: .monospaced))
                Text("exact_sample=\(firewall.exactSampleOverlaps) task_id=\(firewall.taskIDOverlaps) provenance_lineage=\(firewall.provenanceLineageOverlaps) template_family=\(firewall.templateFamilyOverlaps) checked=\(firewall.checkedCount)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("training.datasets.firewall-status")
            .accessibilityLabel(
                Text("Split firewall. \(firewall.summary). Exact sample \(firewall.exactSampleOverlaps), task identifier \(firewall.taskIDOverlaps), provenance lineage \(firewall.provenanceLineageOverlaps), template family \(firewall.templateFamilyOverlaps) overlaps.")
            )
            HStack(spacing: 8) {
                ForEach(TrainingDatasetKind.allCases) { kind in
                    Button("Curate \(kind.title)") {
                        onCurate(kind)
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("training.datasets.curate.\(kind.rawValue)")
                    .accessibilityLabel(Text("Curate \(kind.title) from approved redacted traces"))
                }
            }
            Text("Redaction strips secrets, PII and private paths before private local storage (mode 0600 files, 0700 directory); residual exports fail closed.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.datasets.redaction-note")
            TrainingQLoRAGateNotice(reason: qloraDisabledReason)
            if datasets.isEmpty {
                Text("No curated datasets yet.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            ForEach(datasets) { dataset in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(dataset.id) v\(dataset.version) · \(dataset.kind.title) · \(dataset.exampleCount) example(s)")
                        .font(.system(size: 11, weight: .medium))
                    Text("payload \(dataset.shortSHA)… · redactions \(dataset.redactionCount) · firewall \(dataset.firewallPassed ? "passed" : "blocked")")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.datasets.row.\(dataset.id)")
                .accessibilityLabel(
                    Text("Dataset \(dataset.id) version \(dataset.version), \(dataset.exampleCount) examples, firewall passed \(dataset.firewallPassed).")
                )
            }
        }
    }
}

// MARK: - P2·2 live dataset curation (real /v1/labs/datasets/*)

extension DatasetCurationView {
    struct LiveCurationPanel: View {
        @ObservedObject var store: PipTrainingStore
        let threadOptions: [PipTrainingThreadOption]

        var body: some View {
            VStack(alignment: .leading, spacing: 12) {
                header
                Text("Exports approved Pip threads (or a local chat/text JSONL) into a content-hashed SFT dataset. Redaction strips secrets, PII and private paths before private local storage (mode 0600 files, 0700 directory), and the zero-leakage firewall rejects any overlap with registered held-out eval suites before training can start.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.datasets.live.note")
                messages
                threadExportSection
                Divider()
                importSection
                Divider()
                datasetList
                if let dataset = store.selectedDataset {
                    Divider()
                    datasetDetail(dataset)
                }
            }
            .task {
                await store.refresh()
            }
        }

        private var header: some View {
            HStack(spacing: 10) {
                Text("Dataset curation & split firewall")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text(store.isConnected ? store.provenance.label : "Sample")
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.accentColor.opacity(store.isConnected ? 0.16 : 0.06)))
                    .accessibilityIdentifier("training.datasets.live.provenance")
                    .accessibilityLabel(Text("Runtime provenance \(store.isConnected ? store.provenance.label : "Sample")"))
                Button {
                    Task { await store.refresh() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.plain)
                .help("Refresh datasets")
                .accessibilityIdentifier("training.datasets.live.refresh")
                .accessibilityLabel(Text("Refresh curated datasets"))
            }
        }

        @ViewBuilder
        private var messages: some View {
            if let error = store.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.datasets.live.error")
            } else if let status = store.statusMessage {
                Label(status, systemImage: "checkmark.circle")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.datasets.live.status")
            }
        }

        private var threadExportSection: some View {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text("Export Pip threads")
                        .font(.system(size: 12, weight: .semibold))
                    Spacer()
                    Text("\(store.selectedThreadIds.count) selected")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                if threadOptions.isEmpty {
                    Text("No Pip threads available here. Open Labs from the chat window to pick threads, or import a JSONL file below.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 2) {
                            ForEach(threadOptions) { option in
                                Toggle(isOn: Binding(
                                    get: { store.selectedThreadIds.contains(option.id) },
                                    set: { _ in store.toggleThreadSelection(option.id) }
                                )) {
                                    HStack {
                                        Text(option.title.isEmpty ? option.id : option.title)
                                            .font(.system(size: 11))
                                            .lineLimit(1)
                                        Spacer()
                                        Text("\(option.turnCount) turn(s)")
                                            .font(.system(size: 10, design: .monospaced))
                                            .foregroundStyle(.secondary)
                                    }
                                }
                                .toggleStyle(.checkbox)
                                .accessibilityIdentifier("training.datasets.live.thread.\(option.id)")
                                .accessibilityLabel(Text("Include thread \(option.title) with \(option.turnCount) turns"))
                            }
                        }
                    }
                    .frame(maxHeight: 140)
                }
                HStack(spacing: 8) {
                    TextField("Dataset name (optional)", text: $store.exportDatasetName)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 220)
                        .accessibilityLabel(Text("Dataset name"))
                    Picker("Granularity", selection: $store.exportGranularity) {
                        Text("Whole thread").tag("thread")
                        Text("Turn pairs").tag("turn_pair")
                    }
                    .frame(maxWidth: 200)
                    .accessibilityIdentifier("training.datasets.live.granularity")
                }
                HStack(spacing: 8) {
                    Text("Validation split \(store.formattedValRatioPercent)")
                        .font(.system(size: 11))
                    Slider(value: $store.exportValRatio, in: 0.05...0.5, step: 0.05)
                        .frame(maxWidth: 200)
                        .accessibilityIdentifier("training.datasets.live.val-ratio")
                        .accessibilityLabel(Text("Validation split ratio"))
                    Spacer()
                    Button("Export \(store.selectedThreadIds.count) thread(s)") {
                        Task { await store.exportSelectedThreads() }
                    }
                    .disabled(store.selectedThreadIds.isEmpty || store.isCurating || !store.isConnected)
                    .keyboardShortcut("e", modifiers: [.command, .shift])
                    .accessibilityIdentifier("training.datasets.live.export")
                    .accessibilityLabel(Text("Export selected Pip threads into a redacted, firewall-checked SFT dataset"))
                }
            }
        }

        private var importSection: some View {
            VStack(alignment: .leading, spacing: 6) {
                Text("Import local JSONL")
                    .font(.system(size: 12, weight: .semibold))
                HStack(spacing: 8) {
                    TextField("/path/to/train.jsonl", text: $store.importFilePath)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 11, design: .monospaced))
                        .accessibilityLabel(Text("JSONL file path"))
                    Button("Browse…") {
                        store.browseAndImportJSONL()
                    }
                    .disabled(store.isCurating || !store.isConnected)
                    .accessibilityIdentifier("training.datasets.live.browse")
                    .accessibilityLabel(Text("Choose a local JSONL file and import it"))
                    Button("Import") {
                        Task { await store.importLocalJSONL() }
                    }
                    .disabled(store.importFilePath.isEmpty || store.isCurating || !store.isConnected)
                    .accessibilityIdentifier("training.datasets.live.import")
                    .accessibilityLabel(Text("Import the JSONL file at the entered path"))
                }
                Toggle("Scrub secrets and PII on import", isOn: $store.importScrubSecrets)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 11))
                    .accessibilityIdentifier("training.datasets.live.scrub")
                if store.isCurating {
                    ProgressView()
                        .controlSize(.small)
                        .accessibilityLabel(Text("Curating dataset"))
                }
            }
        }

        private var datasetList: some View {
            VStack(alignment: .leading, spacing: 4) {
                Text("Curated SFT datasets (\(store.datasets.count))")
                    .font(.system(size: 12, weight: .semibold))
                if store.datasets.isEmpty {
                    Text("No curated datasets yet.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                ForEach(store.datasets) { dataset in
                    let isSelected = store.selectedDataset?.datasetId == dataset.datasetId
                    Button {
                        store.selectedDatasetId = dataset.datasetId
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                                .font(.system(size: 10))
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 1) {
                                Text("\(dataset.name) · \(dataset.splitSummaryLabel)")
                                    .font(.system(size: 11, weight: isSelected ? .semibold : .regular))
                                Text("sha \(dataset.shortHash)… · \(dataset.sourceKind) · redactions \(dataset.redactionCount) · firewall \(dataset.firewallPassed ? "passed" : "blocked")")
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("training.datasets.live.row.\(dataset.datasetId)")
                    .accessibilityLabel(
                        Text("Dataset \(dataset.name), \(dataset.splitSummaryLabel), firewall \(dataset.firewallPassed ? "passed" : "blocked")\(isSelected ? ", selected" : "")")
                    )
                }
            }
        }

        private func datasetDetail(_ dataset: LabSftDataset) -> some View {
            VStack(alignment: .leading, spacing: 6) {
                Text("Selected: \(dataset.name)")
                    .font(.system(size: 12, weight: .semibold))
                HStack(spacing: 14) {
                    Text("train \(dataset.trainCount)")
                    Text("val \(dataset.validCount)")
                    Text("total \(dataset.totalCount)")
                    Text("val ratio \(TrainingDisplay.decimal(dataset.valRatio, places: 2))")
                    Text("seed \(dataset.seed)")
                }
                .font(.system(size: 10, design: .monospaced))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.datasets.live.split")
                Text("tokens total \(dataset.tokenStats.totalTokens) · min \(dataset.tokenStats.min) · mean \(TrainingDisplay.oneDecimal(dataset.tokenStats.mean)) · p50 \(dataset.tokenStats.p50) · p95 \(dataset.tokenStats.p95) · max \(dataset.tokenStats.max)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                histogram
                VStack(alignment: .leading, spacing: 2) {
                    Text(dataset.firewallPassed ? "Zero-leakage firewall passed" : "Firewall blocked: held-out overlap detected")
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(dataset.firewallPassed ? Color.accentColor : Color.red)
                    Text("manifest \(dataset.firewallManifestId.isEmpty ? "—" : TrainingDisplay.prefix(dataset.firewallManifestId, length: 16)) · checked suites \(dataset.checkedEvalSuites.isEmpty ? "none registered" : dataset.checkedEvalSuites.joined(separator: ", "))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("redactions \(dataset.redactionCount)\(redactionBreakdown(dataset))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.datasets.live.firewall")
                if !dataset.samplePreview.isEmpty {
                    Text("Formatted examples")
                        .font(.system(size: 11, weight: .semibold))
                    ForEach(Array(dataset.samplePreview.prefix(3).enumerated()), id: \.offset) { index, record in
                        Text("\(index + 1). \(String(record.summaryLine.prefix(280)))")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(4)
                            .accessibilityIdentifier("training.datasets.live.preview.\(index)")
                    }
                }
            }
        }

        private var histogram: some View {
            let rows = store.histogramRows
            let peak = max(rows.map(\.count).max() ?? 1, 1)
            return VStack(alignment: .leading, spacing: 2) {
                ForEach(rows, id: \.bucket) { row in
                    HStack(spacing: 6) {
                        Text(row.bucket)
                            .font(.system(size: 9, design: .monospaced))
                            .frame(width: 70, alignment: .leading)
                        GeometryReader { geo in
                            RoundedRectangle(cornerRadius: 2)
                                .fill(Color.accentColor.opacity(0.55))
                                .frame(width: max(2, geo.size.width * CGFloat(row.count) / CGFloat(peak)))
                        }
                        .frame(height: 8)
                        Text("\(row.count)")
                            .font(.system(size: 9, design: .monospaced))
                            .frame(width: 36, alignment: .trailing)
                    }
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("training.datasets.live.histogram")
            .accessibilityLabel(Text("Token length histogram with \(rows.count) buckets"))
        }

        private func redactionBreakdown(_ dataset: LabSftDataset) -> String {
            guard !dataset.redactionByKind.isEmpty else { return "" }
            let parts = dataset.redactionByKind.keys.sorted().map { "\($0)=\(dataset.redactionByKind[$0] ?? 0)" }
            return " (" + parts.joined(separator: " ") + ")"
        }
    }
}
