// Preference pair and supervised mask inspector with split-firewall status (M8·2).

import SwiftUI

public struct DPOPreferencePairSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let pairID: String
    public let promptTokens: Int
    public let chosenTokens: Int
    public let rejectedTokens: Int
    public let chosenSupervisedTokens: Int
    public let rejectedSupervisedTokens: Int
    public let templateFamily: String
    public let taskID: String
    public let lineageSHA256: String
    public let firewallPassed: Bool
    public let chosenRejectedDistinct: Bool

    public init(
        pairID: String,
        promptTokens: Int,
        chosenTokens: Int,
        rejectedTokens: Int,
        chosenSupervisedTokens: Int,
        rejectedSupervisedTokens: Int,
        templateFamily: String,
        taskID: String,
        lineageSHA256: String,
        firewallPassed: Bool = true,
        chosenRejectedDistinct: Bool = true
    ) {
        self.id = pairID
        self.pairID = pairID
        self.promptTokens = promptTokens
        self.chosenTokens = chosenTokens
        self.rejectedTokens = rejectedTokens
        self.chosenSupervisedTokens = chosenSupervisedTokens
        self.rejectedSupervisedTokens = rejectedSupervisedTokens
        self.templateFamily = templateFamily
        self.taskID = taskID
        self.lineageSHA256 = lineageSHA256
        self.firewallPassed = firewallPassed
        self.chosenRejectedDistinct = chosenRejectedDistinct
    }
}

public struct PreferencePairInspectorView: View {
    public let pairs: [DPOPreferencePairSnapshot]
    /// P4·1: when non-nil the inspector shows live `/v1/labs/preferences` records
    /// and offers capture / import instead of the offline sample fixture.
    public let liveStore: PipDPOStore?

    public init(
        pairs: [DPOPreferencePairSnapshot] = [],
        liveStore: PipDPOStore? = nil
    ) {
        self.pairs = pairs
        self.liveStore = liveStore
    }

    /// Live pair records (merged with the MLX token counts a running DPO job
    /// reports) when a store is attached, else the offline fixture rows.
    private var effectivePairs: [DPOPreferencePairSnapshot] {
        guard let liveStore else { return pairs }
        var liveStats: [String: LabPreferencePair] = [:]
        for item in liveStore.livePairStats {
            liveStats[item.pairId] = item
        }
        return liveStore.displayPairs.map { pair in
            let live = liveStats[pair.pairId]
            return DPOPreferencePairSnapshot(
                pairID: pair.pairId,
                promptTokens: live?.promptTokens ?? pair.promptTokens,
                chosenTokens: live?.chosenTokens ?? pair.chosenTokens,
                rejectedTokens: live?.rejectedTokens ?? pair.rejectedTokens,
                chosenSupervisedTokens: live?.chosenSupervisedTokens
                    ?? pair.chosenSupervisedTokens,
                rejectedSupervisedTokens: live?.rejectedSupervisedTokens
                    ?? pair.rejectedSupervisedTokens,
                templateFamily: pair.templateFamily,
                taskID: pair.taskId.isEmpty ? "—" : pair.taskId,
                lineageSHA256: pair.lineageSha256,
                firewallPassed: true,
                chosenRejectedDistinct: true
            )
        }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Preference pairs & supervised masks")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                if let liveStore {
                    Text(liveStore.isConnected ? liveStore.provenance.label : "Sample")
                        .font(.system(size: 10, weight: .semibold))
                        .accessibilityIdentifier("training.dpo.pairs.provenance")
                        .accessibilityLabel(
                            Text("Runtime provenance \(liveStore.isConnected ? liveStore.provenance.label : "Sample Fixture")")
                        )
                }
            }
            if let liveStore {
                LivePreferenceCapturePanel(store: liveStore)
            }
            Text("Prompt tokens are masked 0 and response/END tokens are masked 1 over exact tokenization; examples exceeding max_seq_len fail closed. Swapped, duplicate, incomplete or token-identical pairs are rejected.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.pairs.mask-note")
                .accessibilityLabel(
                    Text("Prompt masked zero, response masked one. Swapped, duplicate, incomplete and token-identical pairs are rejected without silent truncation.")
                )
            Text("Zero-leakage firewall blocks exact sample content hash, task_id, provenance lineage hash and template-family / same-template-different-seed leakage. A pixel hash alone is insufficient.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.pairs.firewall-status")
                .accessibilityLabel(
                    Text("Split firewall blocks exact sample content hash, task identifier, provenance lineage hash and template family including same-template different-seed leakage. Pixel hash alone is insufficient.")
                )
            if let liveStore {
                Text("Token counts come from \(liveStore.liveTokenizerId ?? "the deterministic byte tokenizer") — the live MLX tokenizer replaces them as soon as a DPO run tokenizes the batch. Held-out pairs (\(liveStore.heldOutPairs.count)) are stored separately and never enter training.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.pairs.tokenizer-note")
                    .accessibilityLabel(
                        Text("Mask token counts come from \(liveStore.liveTokenizerId ?? "the deterministic byte tokenizer"); held-out pairs are stored separately and excluded from training.")
                    )
            }
            if effectivePairs.isEmpty {
                Text("No preference pairs loaded.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.dpo.pairs.empty")
                    .accessibilityLabel(Text("No preference pairs loaded."))
            }
            ForEach(effectivePairs) { pair in
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(pair.pairID)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                        Spacer()
                        Text(pair.firewallPassed ? "firewall passed" : "firewall blocked")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(pair.firewallPassed ? Color.accentColor : Color.red)
                    }
                    Text("prompt_tokens=\(pair.promptTokens) chosen_tokens=\(pair.chosenTokens) rejected_tokens=\(pair.rejectedTokens) chosen_supervised=\(pair.chosenSupervisedTokens) rejected_supervised=\(pair.rejectedSupervisedTokens)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("template_family=\(pair.templateFamily) task_id=\(pair.taskID) lineage=\(TrainingDisplay.prefix(pair.lineageSHA256))… distinct=\(pair.chosenRejectedDistinct)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.dpo.preference-pair.\(pair.pairID)")
                .accessibilityLabel(
                    Text("Preference pair \(pair.pairID), prompt masked zero, response masked one, chosen supervised tokens \(pair.chosenSupervisedTokens), rejected supervised tokens \(pair.rejectedSupervisedTokens), firewall passed \(pair.firewallPassed).")
                )
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.dpo.pairs")
        .accessibilityLabel(
            Text("Preference pair inspector. \(L4Isolation.badge). Isolated predict-only research. Prompt masked zero, response masked one, split firewall enforced.")
        )
    }
}

// MARK: - P4·1 live preference capture (real /v1/labs/preferences)

extension PreferencePairInspectorView {
    /// Dataset picker, Compare-run capture form and JSONL import, all driven by
    /// `POST /v1/labs/preferences`. Pip's chat window appends pairs directly
    /// through "Save as Preference Pair" → "Prefer A / Prefer B".
    struct LivePreferenceCapturePanel: View {
        @ObservedObject var store: PipDPOStore
        @State private var showCaptureForm = false

        var body: some View {
            VStack(alignment: .leading, spacing: 6) {
                datasetRow
                messages
                Text(store.datasetSummary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.pairs.dataset-summary")
                    .accessibilityLabel(Text("Selected preference dataset. \(store.datasetSummary)"))
                actionRow
                if showCaptureForm {
                    captureForm
                }
            }
            .task {
                await store.refresh()
            }
        }

        private var datasetRow: some View {
            HStack(spacing: 6) {
                Text("Dataset")
                    .font(.system(size: 11, weight: .medium))
                Picker("Preference dataset", selection: $store.selectedDatasetId) {
                    if store.datasets.isEmpty {
                        Text("No captured datasets").tag("")
                    }
                    ForEach(store.datasets) { dataset in
                        Text("\(dataset.name) · \(dataset.pairCount) pairs")
                            .tag(dataset.datasetId)
                    }
                }
                .labelsHidden()
                .frame(maxWidth: 280)
                .accessibilityIdentifier("training.dpo.pairs.dataset-picker")
                .accessibilityLabel(Text("Select the captured preference dataset to inspect and train on"))
                Spacer()
                Button {
                    Task { await store.refresh() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.plain)
                .help("Refresh captured preference datasets")
                .accessibilityIdentifier("training.dpo.pairs.refresh")
                .accessibilityLabel(Text("Refresh captured preference datasets"))
            }
            .onChange(of: store.selectedDatasetId) { _, _ in
                Task { await store.loadSelectedDetail() }
            }
        }

        @ViewBuilder
        private var messages: some View {
            if let error = store.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.pairs.error")
                    .accessibilityLabel(Text("Preference capture error. \(error)"))
            } else if let status = store.statusMessage {
                Label(status, systemImage: "checkmark.circle")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.pairs.status")
                    .accessibilityLabel(Text("Preference capture status. \(status)"))
            }
        }

        private var actionRow: some View {
            HStack(spacing: 8) {
                Button(showCaptureForm ? "Hide capture form" : "Add pair from a Compare run") {
                    showCaptureForm.toggle()
                }
                .accessibilityIdentifier("training.dpo.pairs.toggle-capture")
                .accessibilityLabel(
                    Text("Add a preference pair captured from a Compare run or typed by hand")
                )
                Button("Import JSONL…") {
                    store.browseAndImportJSONL(heldOut: false)
                }
                .disabled(!store.isConnected || store.isCapturing)
                .accessibilityIdentifier("training.dpo.pairs.import")
                .accessibilityLabel(Text("Import preference pairs from a local JSONL file"))
                Button("Import held-out JSONL…") {
                    store.browseAndImportJSONL(heldOut: true)
                }
                .disabled(!store.isConnected || store.isCapturing)
                .accessibilityIdentifier("training.dpo.pairs.import-held-out")
                .accessibilityLabel(
                    Text("Import held-out preference pairs that are excluded from training")
                )
                Spacer()
                Text("\(store.pairCount) train · \(store.heldOutPairs.count) held-out")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
        }

        private var captureForm: some View {
            VStack(alignment: .leading, spacing: 4) {
                TextField("Prompt", text: $store.draftPrompt, axis: .vertical)
                    .lineLimit(1...3)
                    .accessibilityIdentifier("training.dpo.pairs.draft-prompt")
                    .accessibilityLabel(Text("Preference pair prompt"))
                TextField("Chosen response", text: $store.draftChosen, axis: .vertical)
                    .lineLimit(1...4)
                    .accessibilityIdentifier("training.dpo.pairs.draft-chosen")
                    .accessibilityLabel(Text("Chosen response"))
                TextField("Rejected response", text: $store.draftRejected, axis: .vertical)
                    .lineLimit(1...4)
                    .accessibilityIdentifier("training.dpo.pairs.draft-rejected")
                    .accessibilityLabel(Text("Rejected response"))
                HStack(spacing: 8) {
                    Toggle("Store as held-out (never trained)", isOn: $store.draftHeldOut)
                        .toggleStyle(.checkbox)
                        .accessibilityIdentifier("training.dpo.pairs.draft-held-out")
                        .accessibilityLabel(
                            Text("Store this pair as a held-out example that never enters training")
                        )
                    Spacer()
                    Button("Save preference pair") {
                        Task { await store.captureDraftPair() }
                    }
                    .disabled(!store.canCaptureDraft)
                    .keyboardShortcut("s", modifiers: [.command, .shift])
                    .accessibilityIdentifier("training.dpo.pairs.save-draft")
                    .accessibilityLabel(
                        Text("Save this prompt, chosen and rejected response as a validated preference pair")
                    )
                }
            }
            .padding(8)
            .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("training.dpo.pairs.capture-form")
            .accessibilityLabel(
                Text("Preference pair capture form. Secrets are redacted and the zero-leakage firewall runs before anything is stored.")
            )
        }
    }
}
