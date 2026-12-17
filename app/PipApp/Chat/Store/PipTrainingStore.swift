// Pip v2 · P2·2 Live Training Lab Store & SwiftUI environment seams.
//
// Keeps all Foundation / Combine / AppKit (`NSOpenPanel`) plumbing out of
// `L4Workbenches/LLMWorkbench/TrainingLab/*.swift` so M7·3 parity checks remain
// strictly satisfied while Training Lab drives real `/v1/labs/datasets/*` and
// `/v1/labs/training/lora` SSE jobs on Apple Silicon MLX.

#if canImport(AppKit)
import AppKit
#endif
import Combine
import Foundation
import PipSchema
import SwiftUI

// MARK: - SwiftUI Environment seams for Labs

public struct PipTrainingThreadOption: Identifiable, Equatable, Sendable {
    public let id: String
    public let title: String
    public let turnCount: Int

    public init(id: String, title: String, turnCount: Int = 0) {
        self.id = id
        self.title = title
        self.turnCount = turnCount
    }
}

private struct PipChatThreadsKey: EnvironmentKey {
    static let defaultValue: [ChatThread] = []
}

private struct PipTrainingThreadOptionsKey: EnvironmentKey {
    static let defaultValue: [PipTrainingThreadOption] = []
}

private struct PipAvailableMlxModelsKey: EnvironmentKey {
    static let defaultValue: [String] = []
}

private struct PipOnAdapterChangedKey: EnvironmentKey {
    static let defaultValue: (() -> Void)? = nil
}

private struct PipSharedTrainingStoreKey: EnvironmentKey {
    static let defaultValue: PipTrainingStore? = nil
}

private struct PipSharedAdapterStoreKey: EnvironmentKey {
    static let defaultValue: PipAdapterStore? = nil
}

public extension EnvironmentValues {
    /// Shared Training Lab store owned by `PipChatStore` (nil in the separate
    /// L4 window and in previews, where views fall back to their own store).
    var pipTrainingStore: PipTrainingStore? {
        get { self[PipSharedTrainingStoreKey.self] }
        set { self[PipSharedTrainingStoreKey.self] = newValue }
    }

    /// Shared LoRA adapter store owned by `PipChatStore`.
    var pipAdapterStore: PipAdapterStore? {
        get { self[PipSharedAdapterStoreKey.self] }
        set { self[PipSharedAdapterStoreKey.self] = newValue }
    }

    var pipChatThreads: [ChatThread] {
        get { self[PipChatThreadsKey.self] }
        set { self[PipChatThreadsKey.self] = newValue }
    }

    var pipTrainingThreadOptions: [PipTrainingThreadOption] {
        get { self[PipTrainingThreadOptionsKey.self] }
        set { self[PipTrainingThreadOptionsKey.self] = newValue }
    }

    var pipAvailableMlxModels: [String] {
        get { self[PipAvailableMlxModelsKey.self] }
        set { self[PipAvailableMlxModelsKey.self] = newValue }
    }

    var pipOnAdapterChanged: (() -> Void)? {
        get { self[PipOnAdapterChangedKey.self] }
        set { self[PipOnAdapterChangedKey.self] = newValue }
    }
}

// MARK: - Live step telemetry point

public struct TrainingStepPoint: Identifiable, Equatable, Sendable {
    public let step: Int
    public let totalSteps: Int
    public let trainLoss: Double
    public let valLoss: Double?
    public let latestValLoss: Double?
    public let learningRate: Double
    public let gradNorm: Double
    public let tokensPerSec: Double
    public let peakMemoryGb: Double
    public let activeMemoryGb: Double
    public let etaSeconds: Double
    public let trainedTokens: Int
    public let progress: Double

    public var id: Int { step }

    public init(
        step: Int,
        totalSteps: Int,
        trainLoss: Double,
        valLoss: Double? = nil,
        latestValLoss: Double? = nil,
        learningRate: Double = 1e-4,
        gradNorm: Double = 0.0,
        tokensPerSec: Double = 0.0,
        peakMemoryGb: Double = 0.0,
        activeMemoryGb: Double = 0.0,
        etaSeconds: Double = 0.0,
        trainedTokens: Int = 0,
        progress: Double = 0.0
    ) {
        self.step = step
        self.totalSteps = totalSteps
        self.trainLoss = trainLoss
        self.valLoss = valLoss
        self.latestValLoss = latestValLoss
        self.learningRate = learningRate
        self.gradNorm = gradNorm
        self.tokensPerSec = tokensPerSec
        self.peakMemoryGb = peakMemoryGb
        self.activeMemoryGb = activeMemoryGb
        self.etaSeconds = etaSeconds
        self.trainedTokens = trainedTokens
        self.progress = progress
    }

    public static func from(event: LabJobEvent) -> TrainingStepPoint? {
        guard event.event == "step" else { return nil }
        guard let step = event.data.intValue("step") else { return nil }
        let total = event.data.intValue("total_steps") ?? max(step, 1)
        let trainLoss = event.data.doubleValue("train_loss") ?? 0.0
        return TrainingStepPoint(
            step: step,
            totalSteps: total,
            trainLoss: trainLoss,
            valLoss: event.data.doubleValue("val_loss"),
            latestValLoss: event.data.doubleValue("latest_val_loss"),
            learningRate: event.data.doubleValue("learning_rate") ?? 0.0,
            gradNorm: event.data.doubleValue("grad_norm") ?? 0.0,
            tokensPerSec: event.data.doubleValue("tokens_per_sec") ?? 0.0,
            peakMemoryGb: event.data.doubleValue("peak_memory_gb") ?? 0.0,
            activeMemoryGb: event.data.doubleValue("active_memory_gb") ?? 0.0,
            etaSeconds: event.data.doubleValue("eta_seconds") ?? 0.0,
            trainedTokens: event.data.intValue("trained_tokens") ?? 0,
            progress: event.data.doubleValue("progress")
                ?? (total > 0 ? Double(step) / Double(total) : 0.0)
        )
    }
}

private extension Dictionary where Key == String, Value == JSONValue {
    func doubleValue(_ key: String) -> Double? {
        guard let value = self[key] else { return nil }
        switch value {
        case .double(let number):
            return number
        case .int(let number):
            return Double(number)
        default:
            return nil
        }
    }

    func intValue(_ key: String) -> Int? {
        guard let num = doubleValue(key) else { return nil }
        return Int(num)
    }

    func stringValue(_ key: String) -> String? {
        guard case .string(let text)? = self[key] else { return nil }
        return text
    }
}

// MARK: - Live Training Lab store

@MainActor
public final class PipTrainingStore: ObservableObject {
    public static let scheduleOptions: [String] = ["cosine", "linear", "constant"]
    public static let availableTargetModules: [String] = [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
    ]
    public static let rankOptions: [Int] = [4, 8, 16, 32, 64]
    public static let learningRatePresets: [Double] = [5e-5, 1e-4, 2e-4, 5e-4]

    // Provenance & discovered models
    @Published public private(set) var provenance: LabProvenanceKind = .sampleFixture
    @Published public private(set) var capabilities: LabCapabilities?
    @Published public private(set) var localMlxModels: [LabLocalMLXModel] = []
    @Published public private(set) var isConnected: Bool = false

    // Datasets
    @Published public private(set) var datasets: [LabSftDataset] = []
    @Published public var selectedDatasetId: String = ""
    @Published public var selectedThreadIds: Set<String> = []
    @Published public var exportDatasetName: String = ""
    @Published public var exportValRatio: Double = 0.2
    @Published public var exportGranularity: String = "thread"
    @Published public var importFilePath: String = ""
    @Published public var importDatasetName: String = ""
    @Published public var importScrubSecrets: Bool = true
    @Published public private(set) var isCurating: Bool = false

    // LoRA training configuration
    @Published public var selectedBaseModel: String = ""
    @Published public var adapterNameDraft: String = ""
    @Published public var loraRank: Int = 8
    @Published public var loraAlpha: Double = 16.0
    @Published public var loraDropout: Double = 0.0
    @Published public var numLayers: Int = 8
    @Published public var targetModules: Set<String> = ["q_proj", "k_proj", "v_proj", "o_proj"]
    @Published public var learningRate: Double = 1e-4
    @Published public var lrSchedule: String = "cosine"
    @Published public var warmupSteps: Int = 0
    @Published public var totalSteps: Int = 20
    @Published public var batchSize: Int = 1
    @Published public var gradAccumulationSteps: Int = 1
    @Published public var maxSeqLength: Int = 512
    @Published public var gradCheckpoint: Bool = true

    // Live job & SSE telemetry
    @Published public private(set) var activeJob: LabJobRecord?
    @Published public private(set) var jobStatus: LabJobStatus?
    @Published public private(set) var activeAdapterId: String?
    @Published public private(set) var lastCompletedAdapterId: String?
    @Published public private(set) var stepHistory: [TrainingStepPoint] = []
    @Published public private(set) var currentStep: Int = 0
    @Published public private(set) var latestTrainLoss: Double?
    @Published public private(set) var latestValLoss: Double?
    @Published public private(set) var latestGradNorm: Double?
    @Published public private(set) var latestTokensPerSec: Double?
    @Published public private(set) var peakMemoryGb: Double = 0.0
    @Published public private(set) var activeMemoryGb: Double = 0.0
    @Published public private(set) var etaSeconds: Double = 0.0
    @Published public private(set) var lastCheckpointPath: String?
    @Published public private(set) var isStartingJob: Bool = false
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

    // MARK: - Derived helpers

    public var selectedDataset: LabSftDataset? {
        datasets.first { $0.datasetId == selectedDatasetId } ?? datasets.first
    }

    public var isRunning: Bool {
        jobStatus == .running || jobStatus == .queued
    }

    public var isPaused: Bool {
        jobStatus == .paused
    }

    public var canStartTraining: Bool {
        isConnected && !isRunning && !isStartingJob
            && !selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !selectedDatasetId.isEmpty
            && !targetModules.isEmpty
    }

    public var orderedTargetModules: [String] {
        Self.availableTargetModules.filter { targetModules.contains($0) }
    }

    public var progressFraction: Double {
        if let last = stepHistory.last {
            return min(1.0, max(0.0, last.progress))
        }
        guard totalSteps > 0 else { return 0.0 }
        return min(1.0, max(0.0, Double(currentStep) / Double(totalSteps)))
    }

    public var formattedLossSummary: String {
        let trainText = latestTrainLoss.map { String(format: "%.3f", $0) } ?? "—"
        let valText = latestValLoss.map { String(format: "%.3f", $0) } ?? "—"
        return "Train \(trainText) · Val \(valText)"
    }

    public var formattedLearningRate: String {
        String(format: "%.1e", learningRate)
    }

    public var formattedValRatioPercent: String {
        "\(Int((exportValRatio * 100.0).rounded()))%"
    }

    public var formattedThroughputSummary: String {
        let tps = latestTokensPerSec.map { String(format: "%.1f tok/s", $0) } ?? "—"
        let gn = latestGradNorm.map { String(format: "grad %.2f", $0) } ?? "grad —"
        let eta = etaSeconds > 0 ? String(format: "ETA %.0fs", etaSeconds) : "ETA —"
        return "\(tps) · \(gn) · \(eta)"
    }

    public var formattedMemorySummary: String {
        String(format: "Active %.2f GB · Peak %.2f GB", activeMemoryGb, peakMemoryGb)
    }

    public func candidateModelIds(fallbackModels: [String]) -> [String] {
        var seen: Set<String> = []
        var result: [String] = []
        for model in localMlxModels.map(\.modelId) + fallbackModels {
            let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty, seen.insert(trimmed).inserted {
                result.append(trimmed)
            }
        }
        let current = selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines)
        if !current.isEmpty, seen.insert(current).inserted {
            result.insert(current, at: 0)
        }
        return result
    }

    public var histogramRows: [(bucket: String, count: Int)] {
        guard let ds = selectedDataset else { return [] }
        let preferredOrder = ["0-128", "129-256", "257-512", "513-1024", "1025-2048", "2049+"]
        var rows: [(String, Int)] = []
        for key in preferredOrder {
            if let count = ds.tokenHistogram[key] {
                rows.append((key, count))
            }
        }
        let extraKeys = ds.tokenHistogram.keys.filter { !preferredOrder.contains($0) }.sorted()
        for key in extraKeys {
            if let count = ds.tokenHistogram[key] {
                rows.append((key, count))
            }
        }
        return rows
    }

    public func toggleThreadSelection(_ threadId: String) {
        if selectedThreadIds.contains(threadId) {
            selectedThreadIds.remove(threadId)
        } else {
            selectedThreadIds.insert(threadId)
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

    // MARK: - Transport binding & refresh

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
            if selectedBaseModel.isEmpty, let first = fallbackModels.first {
                selectedBaseModel = first
            }
            return
        }
        if changed && refreshNow {
            Task { await refresh(fallbackModels: fallbackModels) }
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
            async let datasetsTask = transport.listDatasets()
            let (caps, loadedDatasets) = try await (capsTask, datasetsTask)
            capabilities = caps
            provenance = caps.provenance
            localMlxModels = caps.localMlxModels
            datasets = loadedDatasets
            if selectedDatasetId.isEmpty || !loadedDatasets.contains(where: { $0.datasetId == selectedDatasetId }) {
                selectedDatasetId = loadedDatasets.first?.datasetId ?? ""
            }
            if selectedBaseModel.isEmpty {
                if let loaded = caps.loadedMlxModel, !loaded.isEmpty {
                    selectedBaseModel = loaded
                } else if !caps.activeModel.isEmpty {
                    selectedBaseModel = caps.activeModel
                } else if let first = caps.localMlxModels.first?.modelId {
                    selectedBaseModel = first
                } else if let first = fallbackModels.first {
                    selectedBaseModel = first
                }
            }
            errorMessage = nil
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    // MARK: - Dataset curation

    public func exportSelectedThreads() async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to export threads into an SFT dataset."
            return
        }
        let ids = Array(selectedThreadIds).sorted()
        guard !ids.isEmpty else {
            errorMessage = "Select at least one Pip thread to export."
            return
        }
        isCurating = true
        errorMessage = nil
        statusMessage = nil
        defer { isCurating = false }
        do {
            let trimmedName = exportDatasetName.trimmingCharacters(in: .whitespacesAndNewlines)
            let created = try await transport.exportThreadsToDataset(
                LabExportThreadsRequest(
                    threadIds: ids,
                    name: trimmedName.isEmpty ? nil : trimmedName,
                    valRatio: exportValRatio,
                    seed: 42,
                    includeSystemPrompt: true,
                    granularity: exportGranularity
                )
            )
            datasets.removeAll { $0.datasetId == created.datasetId }
            datasets.insert(created, at: 0)
            selectedDatasetId = created.datasetId
            exportDatasetName = ""
            statusMessage = "Exported \(created.name) (\(created.splitSummaryLabel), \(created.redactionCount) redactions)."
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func importLocalJSONL(path overridePath: String? = nil) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to import a JSONL dataset."
            return
        }
        let target = (overridePath ?? importFilePath).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !target.isEmpty else {
            errorMessage = "Choose a local .jsonl file first."
            return
        }
        isCurating = true
        errorMessage = nil
        statusMessage = nil
        defer { isCurating = false }
        do {
            let trimmedName = importDatasetName.trimmingCharacters(in: .whitespacesAndNewlines)
            let created = try await transport.importDataset(
                LabImportDatasetRequest(
                    path: target,
                    name: trimmedName.isEmpty ? nil : trimmedName,
                    valRatio: exportValRatio,
                    seed: 42,
                    scrubSecrets: importScrubSecrets,
                    rejectSecrets: false
                )
            )
            datasets.removeAll { $0.datasetId == created.datasetId }
            datasets.insert(created, at: 0)
            selectedDatasetId = created.datasetId
            importFilePath = target
            importDatasetName = ""
            statusMessage = "Imported \(created.name) (\(created.splitSummaryLabel), firewall passed)."
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    /// Presents a macOS `NSOpenPanel` for selecting a local `.jsonl` file.
    /// Lives in `PipTrainingStore` so `DatasetCurationView.swift` stays pure SwiftUI.
    public func browseAndImportJSONL() {
        #if canImport(AppKit)
        let panel = NSOpenPanel()
        panel.title = "Import Local SFT JSONL Dataset"
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            importFilePath = url.path
            Task { await importLocalJSONL(path: url.path) }
        }
        #endif
    }

    // MARK: - Live LoRA training job lifecycle

    public func startTraining(onCompleted: (() -> Void)? = nil) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to run live MLX LoRA training."
            return
        }
        let base = selectedBaseModel.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !base.isEmpty, !selectedDatasetId.isEmpty else {
            errorMessage = "Select both a base MLX model and a curated SFT dataset."
            return
        }

        sseTask?.cancel()
        isStartingJob = true
        errorMessage = nil
        statusMessage = nil
        stepHistory = []
        currentStep = 0
        latestTrainLoss = nil
        latestValLoss = nil
        latestGradNorm = nil
        latestTokensPerSec = nil
        peakMemoryGb = 0.0
        activeMemoryGb = 0.0
        etaSeconds = 0.0
        lastCheckpointPath = nil
        lastEventSeq = 0

        let nameDraft = adapterNameDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        let request = LabLoraTrainingRequest(
            baseModel: base,
            datasetId: selectedDatasetId,
            adapterName: nameDraft.isEmpty ? nil : nameDraft,
            title: nameDraft.isEmpty ? "LoRA \(base)" : nameDraft,
            loraRank: loraRank,
            loraAlpha: loraAlpha,
            loraDropout: loraDropout,
            numLayers: numLayers,
            targetModules: orderedTargetModules.isEmpty ? ["q_proj", "v_proj"] : orderedTargetModules,
            learningRate: learningRate,
            lrSchedule: lrSchedule,
            warmupSteps: warmupSteps,
            batchSize: batchSize,
            gradAccumulationSteps: gradAccumulationSteps,
            maxSeqLength: maxSeqLength,
            iters: totalSteps,
            gradCheckpoint: gradCheckpoint,
            valEvery: max(1, min(5, totalSteps)),
            checkpointEvery: max(1, min(10, totalSteps))
        )

        do {
            let started = try await transport.startLoraTraining(request)
            activeJob = started.job
            jobStatus = started.job.status
            activeAdapterId = started.adapterId
            statusMessage = "Started LoRA training job \(started.jobId) → \(started.adapterId)."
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
            let updated = try await transport.pauseJob(id: jobId, reason: "paused from Training Lab")
            activeJob = updated
            jobStatus = updated.status
            statusMessage = "Pause requested for job \(jobId); saving checkpoint…"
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
            statusMessage = "Resumed job \(jobId) from step \(currentStep)."
            beginStreamingEvents(jobId: jobId, afterSeq: lastEventSeq, onCompleted: onCompleted)
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func cancelTraining() async {
        guard let transport, let jobId = activeJob?.id else { return }
        do {
            let updated = try await transport.cancelJob(id: jobId, reason: "cancelled from Training Lab")
            activeJob = updated
            jobStatus = updated.status
            sseTask?.cancel()
            statusMessage = "Cancelled job \(jobId)."
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func applyJobEvent(_ event: LabJobEvent, onCompleted: (() -> Void)? = nil) {
        if event.seq > lastEventSeq {
            lastEventSeq = event.seq
        }
        switch event.event {
        case "step":
            if let point = TrainingStepPoint.from(event: event) {
                if let existing = stepHistory.firstIndex(where: { $0.step == point.step }) {
                    stepHistory[existing] = point
                } else {
                    stepHistory.append(point)
                }
                currentStep = point.step
                totalSteps = max(totalSteps, point.totalSteps)
                latestTrainLoss = point.trainLoss
                if let v = point.valLoss ?? point.latestValLoss {
                    latestValLoss = v
                }
                latestGradNorm = point.gradNorm
                latestTokensPerSec = point.tokensPerSec
                peakMemoryGb = max(peakMemoryGb, point.peakMemoryGb)
                activeMemoryGb = point.activeMemoryGb
                etaSeconds = point.etaSeconds
                jobStatus = .running
            }
        case "checkpoint":
            if let ckpt = event.data.stringValue("checkpoint_path") {
                lastCheckpointPath = ckpt
            }
        case "paused":
            jobStatus = .paused
            if let ckpt = event.data.stringValue("checkpoint_path") {
                lastCheckpointPath = ckpt
            }
            statusMessage = "Paused cleanly at step \(currentStep) with saved checkpoint."
        case "completed":
            jobStatus = .completed
            etaSeconds = 0.0
            if let aid = event.data.stringValue("adapter_id") ?? activeAdapterId {
                lastCompletedAdapterId = aid
                statusMessage = "Completed LoRA adapter \(aid)."
            } else {
                statusMessage = "LoRA training completed."
            }
            onCompleted?()
        case "cancelled":
            jobStatus = .cancelled
            etaSeconds = 0.0
            statusMessage = "Training job cancelled."
        case "failed":
            jobStatus = .failed
            etaSeconds = 0.0
            errorMessage = event.data.stringValue("error") ?? "LoRA training job failed."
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
