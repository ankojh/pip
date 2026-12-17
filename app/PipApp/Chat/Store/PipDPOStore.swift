// Pip v2 · P4·1 Live DPO preference-pair & MLX DPO training store.
//
// Keeps all Foundation / Combine / AppKit (`NSOpenPanel`) plumbing out of
// `L4Workbenches/LLMWorkbench/TrainingLab/DPO/*.swift` so the M8·2 parity checks
// (SwiftUI-only imports, fixed file set, fixed top-level type names) stay
// satisfied while the DPO Lab drives real `/v1/labs/preferences` captures and
// `/v1/labs/training/dpo` SSE jobs on Apple Silicon MLX.
//
// Every number this store publishes arrives from the engine: `dpo_loss`,
// `chosen_reward`, `rejected_reward`, `reward_margin`, `win_accuracy`,
// `kl_divergence` (with its estimator name and nats units, or an explicit
// absent reason), `grad_norm` and `peak_memory_gb`. Nothing is inferred from
// `beta`, which is not a measured KL divergence.

#if canImport(AppKit)
import AppKit
#endif
import Combine
import Foundation
import PipSchema
import SwiftUI

// MARK: - SwiftUI environment seam

private struct PipSharedDPOStoreKey: EnvironmentKey {
    static let defaultValue: PipDPOStore? = nil
}

public extension EnvironmentValues {
    /// Shared DPO Lab store owned by `PipChatStore` (nil in the separate L4
    /// window and in previews, where the views fall back to sample fixtures).
    var pipDPOStore: PipDPOStore? {
        get { self[PipSharedDPOStoreKey.self] }
        set { self[PipSharedDPOStoreKey.self] = newValue }
    }
}

// MARK: - Live metric point

/// One live DPO step as reported by `/v1/labs/jobs/{id}/events`.
public struct DPOMetricPoint: Identifiable, Equatable, Sendable {
    public let step: Int
    public let totalSteps: Int
    public let pairCount: Int
    public let dpoLoss: Double
    public let chosenReward: Double
    public let rejectedReward: Double
    public let rewardMargin: Double
    public let winAccuracy: Double
    public let klDivergence: Double?
    public let klEstimator: String?
    public let klUnits: String?
    public let klAbsentReason: String?
    public let gradNorm: Double
    public let learningRate: Double
    public let peakMemoryGb: Double
    public let activeMemoryGb: Double
    public let etaSeconds: Double
    public let progress: Double

    public var id: Int { step }

    public init(
        step: Int,
        totalSteps: Int,
        pairCount: Int = 0,
        dpoLoss: Double = 0.0,
        chosenReward: Double = 0.0,
        rejectedReward: Double = 0.0,
        rewardMargin: Double = 0.0,
        winAccuracy: Double = 0.0,
        klDivergence: Double? = nil,
        klEstimator: String? = nil,
        klUnits: String? = nil,
        klAbsentReason: String? = nil,
        gradNorm: Double = 0.0,
        learningRate: Double = 0.0,
        peakMemoryGb: Double = 0.0,
        activeMemoryGb: Double = 0.0,
        etaSeconds: Double = 0.0,
        progress: Double = 0.0
    ) {
        self.step = step
        self.totalSteps = totalSteps
        self.pairCount = pairCount
        self.dpoLoss = dpoLoss
        self.chosenReward = chosenReward
        self.rejectedReward = rejectedReward
        self.rewardMargin = rewardMargin
        self.winAccuracy = winAccuracy
        self.klDivergence = klDivergence
        self.klEstimator = klEstimator
        self.klUnits = klUnits
        self.klAbsentReason = klAbsentReason
        self.gradNorm = gradNorm
        self.learningRate = learningRate
        self.peakMemoryGb = peakMemoryGb
        self.activeMemoryGb = activeMemoryGb
        self.etaSeconds = etaSeconds
        self.progress = progress
    }

    public static func from(event: LabJobEvent) -> DPOMetricPoint? {
        guard event.event == "step" else { return nil }
        guard let step = event.data.dpoInt("step") else { return nil }
        let total = event.data.dpoInt("total_steps") ?? max(step, 1)
        return DPOMetricPoint(
            step: step,
            totalSteps: total,
            pairCount: event.data.dpoInt("pair_count") ?? 0,
            dpoLoss: event.data.dpoDouble("dpo_loss") ?? 0.0,
            chosenReward: event.data.dpoDouble("chosen_reward") ?? 0.0,
            rejectedReward: event.data.dpoDouble("rejected_reward") ?? 0.0,
            rewardMargin: event.data.dpoDouble("reward_margin") ?? 0.0,
            winAccuracy: event.data.dpoDouble("win_accuracy") ?? 0.0,
            klDivergence: event.data.dpoDouble("kl_divergence"),
            klEstimator: event.data.dpoString("kl_estimator"),
            klUnits: event.data.dpoString("kl_units"),
            klAbsentReason: event.data.dpoString("kl_absent_reason"),
            gradNorm: event.data.dpoDouble("grad_norm") ?? 0.0,
            learningRate: event.data.dpoDouble("learning_rate") ?? 0.0,
            peakMemoryGb: event.data.dpoDouble("peak_memory_gb") ?? 0.0,
            activeMemoryGb: event.data.dpoDouble("active_memory_gb") ?? 0.0,
            etaSeconds: event.data.dpoDouble("eta_seconds") ?? 0.0,
            progress: event.data.dpoDouble("progress")
                ?? (total > 0 ? Double(step) / Double(total) : 0.0)
        )
    }
}

/// The engine's adapter-off / pre-cached reference parity check against a
/// standalone frozen base forward pass.
public struct DPOReferenceCheck: Equatable, Sendable {
    public let mode: String
    public let pairCount: Int
    public let rowCount: Int
    public let maxAbsError: Double
    public let meanAbsError: Double
    public let tolerance: Double
    public let withinTolerance: Bool
    public let loraModulesToggled: Int

    public init(
        mode: String,
        pairCount: Int = 0,
        rowCount: Int = 0,
        maxAbsError: Double = 0.0,
        meanAbsError: Double = 0.0,
        tolerance: Double = 1e-4,
        withinTolerance: Bool = false,
        loraModulesToggled: Int = 0
    ) {
        self.mode = mode
        self.pairCount = pairCount
        self.rowCount = rowCount
        self.maxAbsError = maxAbsError
        self.meanAbsError = meanAbsError
        self.tolerance = tolerance
        self.withinTolerance = withinTolerance
        self.loraModulesToggled = loraModulesToggled
    }

    public static func from(event: LabJobEvent) -> DPOReferenceCheck? {
        guard event.event == "reference_check" else { return nil }
        guard let mode = event.data.dpoString("mode") else { return nil }
        return DPOReferenceCheck(
            mode: mode,
            pairCount: event.data.dpoInt("pair_count") ?? 0,
            rowCount: event.data.dpoInt("row_count") ?? 0,
            maxAbsError: event.data.dpoDouble("max_abs_error") ?? 0.0,
            meanAbsError: event.data.dpoDouble("mean_abs_error") ?? 0.0,
            tolerance: event.data.dpoDouble("tolerance") ?? 1e-4,
            withinTolerance: event.data.dpoBool("within_tolerance") ?? false,
            loraModulesToggled: event.data.dpoInt("lora_modules_toggled") ?? 0
        )
    }
}

private extension Dictionary where Key == String, Value == JSONValue {
    func dpoDouble(_ key: String) -> Double? {
        switch self[key] {
        case .double(let number)?: return number
        case .int(let number)?: return Double(number)
        default: return nil
        }
    }

    func dpoInt(_ key: String) -> Int? {
        guard let value = dpoDouble(key) else { return nil }
        return Int(value)
    }

    func dpoString(_ key: String) -> String? {
        guard case .string(let text)? = self[key] else { return nil }
        return text
    }

    func dpoBool(_ key: String) -> Bool? {
        guard case .bool(let flag)? = self[key] else { return nil }
        return flag
    }

    func dpoObject(_ key: String) -> [String: JSONValue]? {
        guard case .object(let nested)? = self[key] else { return nil }
        return nested
    }
}

// MARK: - Live DPO Lab store

@MainActor
public final class PipDPOStore: ObservableObject {
    public static let referenceModes: [String] = ["adapter_off", "precache"]
    public static let klEstimators: [String] = [
        "schulman_k3_nats", "schulman_k1_nats", "none",
    ]
    public static let betaPresets: [Double] = [0.01, 0.05, 0.1, 0.3, 0.5]
    public static let minimumSmokePairs = 20

    // Provenance & connection
    @Published public private(set) var provenance: LabProvenanceKind = .sampleFixture
    @Published public private(set) var capabilities: LabCapabilities?
    @Published public private(set) var isConnected = false

    // Preference datasets
    @Published public private(set) var datasets: [LabPreferenceDataset] = []
    @Published public var selectedDatasetId: String = ""
    @Published public private(set) var selectedDetail: LabPreferenceDataset?
    @Published public private(set) var isCapturing = false
    @Published public var newDatasetName: String = ""
    @Published public var importFilePath: String = ""

    // Manual / Compare-run capture form
    @Published public var draftPrompt: String = ""
    @Published public var draftChosen: String = ""
    @Published public var draftRejected: String = ""
    @Published public var draftHeldOut: Bool = false

    // DPO hyperparameters
    @Published public var selectedBaseModel: String = ""
    @Published public var adapterNameDraft: String = ""
    @Published public var beta: Double = 0.1
    @Published public var labelSmoothing: Double = 0.0
    @Published public var sftWeight: Double = 0.0
    @Published public var referenceMode: String = "adapter_off"
    @Published public var klEstimator: String = "schulman_k3_nats"
    @Published public var verifyReference: Bool = false
    @Published public var loraRank: Int = 8
    @Published public var loraAlpha: Double = 16.0
    @Published public var numLayers: Int = 8
    @Published public var targetModules: Set<String> = ["q_proj", "v_proj"]
    @Published public var learningRate: Double = 1e-5
    @Published public var totalSteps: Int = 20
    @Published public var batchSize: Int = 1
    @Published public var gradAccumulationSteps: Int = 1
    @Published public var maxSeqLength: Int = 1_024
    @Published public var maxPromptLength: Int = 512
    @Published public var gradCheckpoint: Bool = true

    // Live job & SSE telemetry
    @Published public private(set) var activeJob: LabJobRecord?
    @Published public private(set) var jobStatus: LabJobStatus?
    @Published public private(set) var activeAdapterId: String?
    @Published public private(set) var lastCompletedAdapterId: String?
    @Published public private(set) var metrics: [DPOMetricPoint] = []
    @Published public private(set) var currentStep: Int = 0
    @Published public private(set) var referenceCheck: DPOReferenceCheck?
    @Published public private(set) var livePairStats: [LabPreferencePair] = []
    @Published public private(set) var liveTokenizerId: String?
    @Published public private(set) var peakMemoryGb: Double = 0.0
    @Published public private(set) var lastCheckpointPath: String?
    @Published public private(set) var isStartingJob = false
    @Published public private(set) var errorMessage: String?
    @Published public private(set) var statusMessage: String?

    private var transport: PipLabsTransport?
    private var sseTask: Task<Void, Never>?
    private var lastEventSeq: Int = 0

    public init(transport: PipLabsTransport? = nil) {
        self.transport = transport
        self.isConnected = transport != nil
    }

    deinit {
        sseTask?.cancel()
    }

    // MARK: Derived helpers

    public var selectedDataset: LabPreferenceDataset? {
        if let detail = selectedDetail, detail.datasetId == selectedDatasetId {
            return detail
        }
        return datasets.first { $0.datasetId == selectedDatasetId } ?? datasets.first
    }

    public var displayPairs: [LabPreferencePair] {
        selectedDataset?.displayPairs ?? []
    }

    public var heldOutPairs: [LabPreferencePair] {
        selectedDataset?.heldOutPairs ?? []
    }

    public var isRunning: Bool {
        jobStatus == .running || jobStatus == .queued
    }

    public var isPaused: Bool {
        jobStatus == .paused
    }

    public var pairCount: Int {
        selectedDataset?.pairCount ?? 0
    }

    public var canStartTraining: Bool {
        isConnected && !isRunning && !isStartingJob
            && !selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !selectedDatasetId.isEmpty
            && pairCount > 0
            && !targetModules.isEmpty
    }

    public var canCaptureDraft: Bool {
        isConnected && !isCapturing
            && !draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !draftChosen.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !draftRejected.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    public var orderedTargetModules: [String] {
        PipTrainingStore.availableTargetModules.filter { targetModules.contains($0) }
    }

    public var progressFraction: Double {
        if let last = metrics.last {
            return min(1.0, max(0.0, last.progress))
        }
        guard totalSteps > 0 else { return 0.0 }
        return min(1.0, max(0.0, Double(currentStep) / Double(totalSteps)))
    }

    public var latestMetric: DPOMetricPoint? { metrics.last }

    public var initialRewardMargin: Double? { metrics.first?.rewardMargin }

    public var rewardMarginDelta: Double? {
        guard let first = metrics.first, let last = metrics.last, metrics.count > 1 else {
            return nil
        }
        return last.rewardMargin - first.rewardMargin
    }

    /// `true` only when the engine reported a strictly increasing margin.
    public var rewardMarginImproved: Bool {
        (rewardMarginDelta ?? 0.0) > 0.0
    }

    public var klStatusSummary: String {
        guard let latest = metrics.last else {
            return "KL not measured yet: no DPO step has reported a token-level estimator value."
        }
        if let value = latest.klDivergence,
           let estimator = latest.klEstimator,
           let units = latest.klUnits {
            return "KL measured (\(estimator)): \(Self.decimal(value, places: 6)) \(units)"
        }
        let reason = latest.klAbsentReason
            ?? "KL divergence was not explicitly computed; beta is not a measured KL value"
        return "KL not measured: \(reason)"
    }

    var displayedReferenceMode: String? {
        if let activeJob {
            return activeJob.metadata.dpoString("reference_mode")
        }
        return referenceMode
    }

    public var referenceSummary: String {
        guard let check = referenceCheck else {
            let mode = displayedReferenceMode ?? "unavailable"
            return "Shared-base reference (\(mode)): parity against a standalone frozen base forward pass has not been measured in this run."
        }
        let verdict = check.withinTolerance ? "within" : "OUTSIDE"
        return "Shared-base reference (\(check.mode)): max |Δ logprob| \(Self.decimal(check.maxAbsError, places: 8)) nats over \(check.rowCount) rows is \(verdict) the \(Self.decimal(check.tolerance, places: 8)) tolerance; \(check.loraModulesToggled) LoRA modules toggled off."
    }

    public var memorySummary: String {
        let active = metrics.last?.activeMemoryGb ?? 0.0
        return "Active \(Self.decimal(active, places: 2)) GB · Peak \(Self.decimal(peakMemoryGb, places: 2)) GB"
    }

    public var datasetSummary: String {
        guard let dataset = selectedDataset else { return "No preference dataset captured yet." }
        return "\(dataset.name) · \(dataset.splitSummaryLabel) · sha256 \(dataset.shortHash)… · \(dataset.redactionCount) redactions"
    }

    public func candidateModelIds(fallbackModels: [String]) -> [String] {
        var result = availableBaseModels(fallbackModels: fallbackModels)
        let current = selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines)
        if !current.isEmpty, !result.contains(current) {
            result.insert(current, at: 0)
        }
        return result
    }

    private func availableBaseModels(fallbackModels: [String]) -> [String] {
        var seen: Set<String> = []
        let isLocalMLX = capabilities?.activeProvider == ChatProviderPreset.mlxLocal.rawValue
        let activeMLX = isLocalMLX ? capabilities?.activeModel : nil
        let preferred = [capabilities?.loadedMlxModel, activeMLX].compactMap { $0 }
        let discovered = capabilities?.localMlxModels.map(\.modelId) ?? []
        let fallback = isLocalMLX ? fallbackModels : []
        return (preferred + discovered + fallback).compactMap { model in
            let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
            return !trimmed.isEmpty && seen.insert(trimmed).inserted ? trimmed : nil
        }
    }

    public func toggleTargetModule(_ module: String) {
        if targetModules.contains(module) {
            if targetModules.count > 1 {
                targetModules.remove(module)
            }
        } else {
            targetModules.insert(module)
        }
    }

    public func dismissMessages() {
        errorMessage = nil
        statusMessage = nil
    }

    /// Decimal formatting without `String(format:)` so the L4 views stay free of
    /// Foundation formatting in their own sources.
    public static func decimal(_ value: Double, places: Int) -> String {
        guard value.isFinite else { return "—" }
        let scale = pow(10.0, Double(places))
        let rounded = (value * scale).rounded() / scale
        var text = String(rounded)
        if text.hasSuffix(".0"), places == 0 {
            text.removeLast(2)
        }
        return text
    }

    // MARK: Transport binding & refresh

    public func attachTransport(
        _ transport: PipLabsTransport?,
        fallbackModels: [String] = [],
        refreshNow: Bool = true
    ) {
        let changed = self.transport !== transport
        self.transport = transport
        self.isConnected = transport != nil
        if transport == nil {
            provenance = .sampleFixture
            datasets = []
            selectedDetail = nil
            if selectedBaseModel.isEmpty, let first = fallbackModels.first {
                selectedBaseModel = first
            }
            return
        }
        if changed && refreshNow {
            Task { await refresh(fallbackModels: fallbackModels) }
        }
    }

    public func updateCapabilities(_ caps: LabCapabilities?) {
        capabilities = caps
        if let caps {
            provenance = caps.provenance
        }
    }

    public func refresh(fallbackModels: [String] = []) async {
        guard let transport else {
            provenance = .sampleFixture
            isConnected = false
            return
        }
        isConnected = true
        do {
            async let capsTask = transport.fetchCapabilities()
            async let listTask = transport.listPreferenceDatasets()
            let (caps, loaded) = try await (capsTask, listTask)
            capabilities = caps
            provenance = caps.provenance
            datasets = loaded
            if selectedDatasetId.isEmpty
                || !loaded.contains(where: { $0.datasetId == selectedDatasetId }) {
                selectedDatasetId = loaded.first?.datasetId ?? ""
            }
            let models = availableBaseModels(fallbackModels: fallbackModels)
            let current = selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines)
            let inheritedChatModel = caps.activeProvider != ChatProviderPreset.mlxLocal.rawValue
                && current == caps.activeModel && !models.contains(current)
            if current.isEmpty || inheritedChatModel {
                selectedBaseModel = models.first ?? ""
            }
            errorMessage = nil
            if !selectedDatasetId.isEmpty {
                await loadSelectedDetail()
            }
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func loadSelectedDetail() async {
        guard let transport, !selectedDatasetId.isEmpty else { return }
        do {
            selectedDetail = try await transport.fetchPreferenceDataset(id: selectedDatasetId)
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    // MARK: Preference capture

    private func applyCaptured(_ dataset: LabPreferenceDataset, verb: String) {
        datasets.removeAll { $0.datasetId == dataset.datasetId }
        datasets.insert(dataset, at: 0)
        selectedDatasetId = dataset.datasetId
        selectedDetail = nil
        let shortfall = max(0, Self.minimumSmokePairs - dataset.pairCount)
        let hint = shortfall > 0
            ? " \(shortfall) more pair(s) reach the \(Self.minimumSmokePairs)-pair bounded smoke-run floor."
        : ""
        statusMessage = "\(verb) → \(dataset.name): \(dataset.splitSummaryLabel), \(dataset.redactionCount) redactions, firewall passed.\(hint)"
    }

    /// Append one pair captured from two assistant turns of a forked thread.
    @discardableResult
    public func capturePairFromTurns(
        chosenTurnId: String,
        rejectedTurnId: String,
        promptTurnId: String? = nil,
        sourceKind: String = "forked_thread",
        templateFamily: String? = nil
    ) async -> Bool {
        guard let transport else {
            errorMessage = "Connect the Pip engine to capture preference pairs."
            return false
        }
        isCapturing = true
        errorMessage = nil
        statusMessage = nil
        defer { isCapturing = false }
        let trimmedName = newDatasetName.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            let dataset = try await transport.capturePreferencePairs(
                LabPreferenceCaptureRequest(
                    datasetId: selectedDatasetId.isEmpty ? nil : selectedDatasetId,
                    name: trimmedName.isEmpty ? nil : trimmedName,
                    captures: [
                        LabPreferenceTurnCapture(
                            chosenTurnId: chosenTurnId,
                            rejectedTurnId: rejectedTurnId,
                            promptTurnId: promptTurnId,
                            sourceKind: sourceKind,
                            templateFamily: templateFamily
                        )
                    ]
                )
            )
            applyCaptured(dataset, verb: "Saved preference pair")
            await loadSelectedDetail()
            return true
        } catch {
            errorMessage = Self.describe(error)
            return false
        }
    }

    /// Append the manually typed / Compare-run `(prompt, chosen, rejected)` draft.
    public func captureDraftPair() async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to capture preference pairs."
            return
        }
        isCapturing = true
        errorMessage = nil
        statusMessage = nil
        defer { isCapturing = false }
        let trimmedName = newDatasetName.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            let dataset = try await transport.capturePreferencePairs(
                LabPreferenceCaptureRequest(
                    datasetId: selectedDatasetId.isEmpty ? nil : selectedDatasetId,
                    name: trimmedName.isEmpty ? nil : trimmedName,
                    pairs: [
                        LabPreferencePairInput(
                            prompt: draftPrompt.trimmingCharacters(in: .whitespacesAndNewlines),
                            chosen: draftChosen.trimmingCharacters(in: .whitespacesAndNewlines),
                            rejected: draftRejected.trimmingCharacters(
                                in: .whitespacesAndNewlines
                            ),
                            sourceKind: "compare_run",
                            heldOut: draftHeldOut
                        )
                    ]
                )
            )
            draftPrompt = ""
            draftChosen = ""
            draftRejected = ""
            draftHeldOut = false
            applyCaptured(dataset, verb: "Captured preference pair")
            await loadSelectedDetail()
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func importPreferenceJSONL(path overridePath: String? = nil, heldOut: Bool = false) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to import preference pairs."
            return
        }
        let target = (overridePath ?? importFilePath)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else {
            errorMessage = "Choose a local preference .jsonl file first."
            return
        }
        isCapturing = true
        errorMessage = nil
        statusMessage = nil
        defer { isCapturing = false }
        let trimmedName = newDatasetName.trimmingCharacters(in: .whitespacesAndNewlines)
        do {
            let dataset = try await transport.capturePreferencePairs(
                LabPreferenceCaptureRequest(
                    datasetId: selectedDatasetId.isEmpty ? nil : selectedDatasetId,
                    name: trimmedName.isEmpty ? nil : trimmedName,
                    importPath: target,
                    importHeldOut: heldOut
                )
            )
            importFilePath = target
            applyCaptured(dataset, verb: heldOut ? "Imported held-out pairs" : "Imported pairs")
            await loadSelectedDetail()
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    /// Presents a macOS `NSOpenPanel` for a local preference `.jsonl` file.
    public func browseAndImportJSONL(heldOut: Bool = false) {
        #if canImport(AppKit)
        let panel = NSOpenPanel()
        panel.title = heldOut
            ? "Import Held-Out Preference Pairs (JSONL)"
            : "Import Preference Pairs (JSONL)"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            importFilePath = url.path
            Task { await importPreferenceJSONL(path: url.path, heldOut: heldOut) }
        }
        #endif
    }

    public func deleteSelectedDataset() async {
        guard let transport, !selectedDatasetId.isEmpty else { return }
        let target = selectedDatasetId
        do {
            _ = try await transport.deletePreferenceDataset(id: target)
            datasets.removeAll { $0.datasetId == target }
            selectedDetail = nil
            selectedDatasetId = datasets.first?.datasetId ?? ""
            statusMessage = "Deleted preference dataset \(target)."
            if !selectedDatasetId.isEmpty {
                await loadSelectedDetail()
            }
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    // MARK: Live DPO job lifecycle

    public func startTraining(onCompleted: (() -> Void)? = nil) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to run live MLX DPO training."
            return
        }
        let base = selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !base.isEmpty, !selectedDatasetId.isEmpty else {
            errorMessage = "Select both a base MLX model and a captured preference dataset."
            return
        }

        sseTask?.cancel()
        isStartingJob = true
        errorMessage = nil
        statusMessage = nil
        metrics = []
        currentStep = 0
        referenceCheck = nil
        livePairStats = []
        liveTokenizerId = nil
        peakMemoryGb = 0.0
        lastCheckpointPath = nil
        lastEventSeq = 0

        let nameDraft = adapterNameDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let request = LabDpoTrainingRequest(
            baseModel: base,
            datasetId: selectedDatasetId,
            adapterName: nameDraft.isEmpty ? nil : nameDraft,
            title: nameDraft.isEmpty ? "DPO \(base)" : nameDraft,
            beta: beta,
            labelSmoothing: labelSmoothing,
            sftWeight: sftWeight,
            referenceMode: referenceMode,
            klEstimator: klEstimator,
            verifyReference: verifyReference,
            maxPromptLength: maxPromptLength,
            loraRank: loraRank,
            loraAlpha: loraAlpha,
            numLayers: numLayers,
            targetModules: orderedTargetModules.isEmpty
                ? ["q_proj", "v_proj"]
                : orderedTargetModules,
            learningRate: learningRate,
            warmupSteps: 0,
            batchSize: batchSize,
            gradAccumulationSteps: gradAccumulationSteps,
            maxSeqLength: maxSeqLength,
            iters: totalSteps,
            gradCheckpoint: gradCheckpoint,
            checkpointEvery: max(1, min(10, totalSteps))
        )

        do {
            let started = try await transport.startDpoTraining(request)
            activeJob = started.job
            jobStatus = started.job.status
            activeAdapterId = started.adapterId
            statusMessage = "Started DPO job \(started.jobId) on \(started.pairCount) preference pair(s) → \(started.adapterId)."
            isStartingJob = false
            beginStreamingEvents(jobId: started.jobId, afterSeq: 0, onCompleted: onCompleted)
        } catch {
            isStartingJob = false
            errorMessage = Self.describe(error)
        }
    }

    public func pauseTraining() async {
        guard let transport, let jobId = activeJob?.id else { return }
        do {
            let updated = try await transport.pauseJob(id: jobId, reason: "paused from DPO Lab")
            activeJob = updated
            jobStatus = updated.status
            statusMessage = "Pause requested for DPO job \(jobId); saving adapter checkpoint…"
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func resumeTraining(onCompleted: (() -> Void)? = nil) async {
        guard let transport, let jobId = activeJob?.id else { return }
        do {
            let updated = try await transport.resumeJob(id: jobId)
            activeJob = updated
            jobStatus = updated.status
            statusMessage = "Resumed DPO job \(jobId) from step \(currentStep)."
            beginStreamingEvents(jobId: jobId, afterSeq: lastEventSeq, onCompleted: onCompleted)
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func cancelTraining() async {
        guard let transport, let jobId = activeJob?.id else { return }
        do {
            let updated = try await transport.cancelJob(id: jobId, reason: "cancelled from DPO Lab")
            activeJob = updated
            jobStatus = updated.status
            sseTask?.cancel()
            statusMessage = "Cancelled DPO job \(jobId)."
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func applyJobEvent(_ event: LabJobEvent, onCompleted: (() -> Void)? = nil) {
        if event.seq > lastEventSeq {
            lastEventSeq = event.seq
        }
        switch event.event {
        case "pairs":
            liveTokenizerId = event.data.dpoString("tokenizer_id")
            if case .array(let rows)? = event.data["pairs"] {
                livePairStats = rows.compactMap { row -> LabPreferencePair? in
                    guard case .object(let fields) = row,
                          let pairId = fields.dpoString("pair_id") else { return nil }
                    return LabPreferencePair(
                        pairId: pairId,
                        maskTokenizer: liveTokenizerId ?? "mlx_tokenizer",
                        promptTokens: fields.dpoInt("prompt_tokens") ?? 0,
                        chosenTokens: fields.dpoInt("chosen_tokens") ?? 0,
                        rejectedTokens: fields.dpoInt("rejected_tokens") ?? 0,
                        chosenSupervisedTokens: fields.dpoInt("chosen_supervised_tokens") ?? 0,
                        rejectedSupervisedTokens: fields.dpoInt(
                            "rejected_supervised_tokens"
                        ) ?? 0,
                        promptMasked: fields.dpoBool("prompt_masked") ?? true
                    )
                }
            }
        case "reference_check":
            if let check = DPOReferenceCheck.from(event: event) {
                referenceCheck = check
                if !check.withinTolerance {
                    errorMessage = "Shared-base reference parity exceeded the \(Self.decimal(check.tolerance, places: 8)) nats tolerance (max |Δ| \(Self.decimal(check.maxAbsError, places: 8)))."
                }
            }
        case "reference_cache":
            if let count = event.data.dpoInt("pair_count") {
                statusMessage = "Pre-cached frozen reference log-probabilities for \(count) pair(s) with the adapter scaled to 0.0 (one copy of the base weights)."
            }
        case "resumed":
            jobStatus = .running
            if let step = event.data.dpoInt("step") {
                currentStep = max(currentStep, step)
                statusMessage = "Resumed from the saved adapter checkpoint at step \(step); earlier steps are not replayed."
            }
        case "step":
            if let point = DPOMetricPoint.from(event: event) {
                if let existing = metrics.firstIndex(where: { $0.step == point.step }) {
                    metrics[existing] = point
                } else {
                    metrics.append(point)
                }
                currentStep = point.step
                totalSteps = max(totalSteps, point.totalSteps)
                peakMemoryGb = max(peakMemoryGb, point.peakMemoryGb)
                jobStatus = .running
            }
        case "checkpoint":
            if let path = event.data.dpoString("checkpoint_path") {
                lastCheckpointPath = path
            }
        case "paused":
            jobStatus = .paused
            if let path = event.data.dpoString("checkpoint_path") {
                lastCheckpointPath = path
            }
            statusMessage = "Paused cleanly at step \(currentStep) with a saved adapter checkpoint."
        case "completed":
            jobStatus = .completed
            let result = event.data.dpoObject("result")
            if let adapterId = result?.dpoString("adapter_id") ?? activeAdapterId {
                lastCompletedAdapterId = adapterId
                statusMessage = "Completed DPO adapter \(adapterId)."
            } else {
                statusMessage = "DPO training completed."
            }
            onCompleted?()
        case "cancelled":
            jobStatus = .cancelled
            statusMessage = "DPO job cancelled."
        case "error", "failed":
            jobStatus = .failed
            errorMessage = event.data.dpoString("error") ?? "DPO training job failed."
        default:
            break
        }
    }

    private func beginStreamingEvents(
        jobId: String,
        afterSeq: Int,
        onCompleted: (() -> Void)?
    ) {
        sseTask?.cancel()
        guard let transport else { return }
        sseTask = Task { [weak self] in
            guard let self else { return }
            do {
                let stream = transport.streamJobEvents(jobId: jobId, afterSeq: afterSeq)
                for try await event in stream {
                    if Task.isCancelled { break }
                    self.applyJobEvent(event, onCompleted: onCompleted)
                    if event.event == "completed"
                        || event.event == "cancelled"
                        || event.event == "failed"
                        || event.event == "error"
                        || event.event == "paused"
                    {
                        break
                    }
                }
            } catch {
                if !Task.isCancelled {
                    self.errorMessage = Self.describe(error)
                }
            }
        }
    }

    private static func describe(_ error: Error) -> String {
        if let api = error as? PipChatAPIError {
            return api.description
        }
        return String(describing: error)
    }
}
