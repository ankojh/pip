// Pip v2 · P2·2 Live LoRA Adapter Store.
//
// Manages real LoRA adapter listing, hot-swap attach/detach, live adapter scale
// (0.0–2.0), fusing into an immutable cloned MLX checkpoint, and safe deletion
// (disabled while active). Lives outside `L4Workbenches/LLMWorkbench/Weights/`
// so M7·2 parity checks remain strictly satisfied.

import Combine
import Foundation

@MainActor
public final class PipAdapterStore: ObservableObject {
    @Published public private(set) var adapters: [LabLoraAdapter] = []
    @Published public private(set) var activeAdapterId: String?
    @Published public private(set) var activeAdapterName: String?
    @Published public private(set) var activeAdapterPath: String?
    @Published public var adapterScale: Double = 1.0
    @Published public private(set) var provenance: LabProvenanceKind = .sampleFixture
    @Published public private(set) var isConnected: Bool = false
    @Published public private(set) var isBusy: Bool = false
    @Published public private(set) var isFusing: Bool = false
    @Published public private(set) var lastFuseResult: LabAdapterFuseResponse?
    @Published public private(set) var errorMessage: String?
    @Published public private(set) var statusMessage: String?

    private var transport: PipLabsTransport?
    private var onAdapterChanged: (() -> Void)?

    public init(
        transport: PipLabsTransport? = nil,
        onAdapterChanged: (() -> Void)? = nil
    ) {
        self.transport = transport
        self.onAdapterChanged = onAdapterChanged
        self.isConnected = transport != nil
    }

    public var hasActiveAdapter: Bool {
        activeAdapterId != nil
    }

    public var formattedScale: String {
        String(format: "%.2f×", adapterScale)
    }

    /// Whether this store talks to a real daemon (vs. an offline sample preview).
    public var provenanceLabel: String {
        isConnected ? provenance.label : LabProvenanceKind.sampleFixture.label
    }

    public var activeAdapter: LabLoraAdapter? {
        guard let activeAdapterId else { return nil }
        return adapters.first { $0.adapterId == activeAdapterId }
    }

    public var isBypassedToBase: Bool {
        hasActiveAdapter && adapterScale <= 0.0001
    }

    public func attachTransport(
        _ transport: PipLabsTransport?,
        onAdapterChanged: (() -> Void)? = nil,
        refreshNow: Bool = true
    ) {
        let changed = self.transport !== transport
        self.transport = transport
        if let onAdapterChanged {
            self.onAdapterChanged = onAdapterChanged
        }
        self.isConnected = transport != nil
        if transport == nil {
            provenance = .sampleFixture
            adapters = []
            activeAdapterId = nil
            activeAdapterName = nil
            activeAdapterPath = nil
            adapterScale = 1.0
            return
        }
        if changed && refreshNow {
            Task { await refresh() }
        }
    }

    public func setOnAdapterChanged(_ callback: (() -> Void)?) {
        onAdapterChanged = callback
    }

    /// Mirror active-adapter state learned elsewhere (chat pill toggle,
    /// capabilities refresh) without a network round trip.
    public func syncActiveState(
        activeAdapterId: String?,
        name: String?,
        path: String?,
        scale: Double
    ) {
        self.activeAdapterId = activeAdapterId
        self.activeAdapterName = activeAdapterId == nil
            ? nil
            : (name ?? activeAdapterId.map { adapterName(for: $0) })
        self.activeAdapterPath = activeAdapterId == nil ? nil : path
        self.adapterScale = activeAdapterId == nil ? 1.0 : min(2.0, max(0.0, scale))
        syncActiveFlags()
    }

    public func refresh() async {
        guard let transport else {
            isConnected = false
            provenance = .sampleFixture
            return
        }
        isConnected = true
        do {
            async let listTask = transport.listAdapters()
            async let capsTask = transport.fetchCapabilities()
            let (list, caps) = try await (listTask, capsTask)
            adapters = list.adapters
            activeAdapterId = list.activeAdapterId
            activeAdapterName = list.activeAdapterName
            activeAdapterPath = list.activeAdapterPath
            adapterScale = list.adapterScale
            provenance = caps.provenance
            errorMessage = nil
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func activate(adapterId: String, scale: Double? = nil) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to hot-swap LoRA adapters."
            return
        }
        let clamped = min(2.0, max(0.0, scale ?? adapterScale))
        isBusy = true
        errorMessage = nil
        defer { isBusy = false }
        do {
            let response = try await transport.activateAdapter(id: adapterId, scale: clamped)
            activeAdapterId = response.activeAdapterId
            activeAdapterName = response.activeAdapterName ?? adapterName(for: response.activeAdapterId)
            activeAdapterPath = response.activeAdapterPath
            adapterScale = response.adapterScale
            syncActiveFlags()
            let swapNote = response.hotSwapped ? "hot-swapped (0 base reloads)" : "armed for next MLX turn"
            statusMessage = "Active LoRA: \(activeAdapterName ?? adapterId) at \(formattedScale) · \(swapNote)."
            onAdapterChanged?()
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func applyScale(_ scale: Double) async {
        let clamped = min(2.0, max(0.0, scale))
        adapterScale = clamped
        guard let activeId = activeAdapterId else { return }
        await activate(adapterId: activeId, scale: clamped)
    }

    public func detach() async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to detach LoRA adapters."
            return
        }
        isBusy = true
        errorMessage = nil
        defer { isBusy = false }
        do {
            let response = try await transport.detachAdapter()
            activeAdapterId = response.activeAdapterId
            activeAdapterName = nil
            activeAdapterPath = nil
            adapterScale = response.adapterScale
            syncActiveFlags()
            statusMessage = "Detached LoRA adapter · reverted cleanly to Base weights."
            onAdapterChanged?()
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func fuse(
        adapterId: String,
        scale: Double? = nil,
        outputName: String? = nil,
        dequantize: Bool = false
    ) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to fuse a LoRA adapter."
            return
        }
        isFusing = true
        errorMessage = nil
        statusMessage = nil
        defer { isFusing = false }
        do {
            let effectiveScale = scale ?? (activeAdapterId == adapterId ? adapterScale : 1.0)
            let result = try await transport.fuseAdapter(
                id: adapterId,
                scale: effectiveScale,
                outputName: outputName,
                dequantize: dequantize
            )
            lastFuseResult = result
            statusMessage = "Fused immutable checkpoint '\(result.fusedModelId)' (base weights untouched)."
            onAdapterChanged?()
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func delete(adapterId: String) async {
        guard let transport else {
            errorMessage = "Connect the Pip engine to delete a LoRA adapter."
            return
        }
        if activeAdapterId == adapterId {
            errorMessage = "Detach the active adapter before deleting it."
            return
        }
        isBusy = true
        errorMessage = nil
        defer { isBusy = false }
        do {
            _ = try await transport.deleteAdapter(id: adapterId)
            adapters.removeAll { $0.adapterId == adapterId }
            statusMessage = "Deleted adapter \(adapterId)."
            onAdapterChanged?()
        } catch {
            errorMessage = Self.describe(error)
        }
    }

    public func dismissMessages() {
        errorMessage = nil
        statusMessage = nil
    }

    private func adapterName(for adapterId: String) -> String {
        adapters.first(where: { $0.adapterId == adapterId })?.name ?? adapterId
    }

    private func syncActiveFlags() {
        adapters = adapters.map { item in
            let active = item.adapterId == activeAdapterId
            return LabLoraAdapter(
                adapterId: item.adapterId,
                name: item.name,
                baseModel: item.baseModel,
                baseModelPath: item.baseModelPath,
                datasetId: item.datasetId,
                datasetSha256: item.datasetSha256,
                createdAtMs: item.createdAtMs,
                updatedAtMs: item.updatedAtMs,
                provenance: item.provenance,
                status: item.status,
                hyperparameters: item.hyperparameters,
                stepsCompleted: item.stepsCompleted,
                totalSteps: item.totalSteps,
                initialTrainLoss: item.initialTrainLoss,
                finalTrainLoss: item.finalTrainLoss,
                initialValLoss: item.initialValLoss,
                finalValLoss: item.finalValLoss,
                trainedTokens: item.trainedTokens,
                peakMemoryGb: item.peakMemoryGb,
                adapterPath: item.adapterPath,
                weightsSha256: item.weightsSha256,
                baseWeightsVerifiedUntouched: item.baseWeightsVerifiedUntouched,
                isActive: active,
                activeScale: active ? adapterScale : nil
            )
        }
    }

    private static func describe(_ error: Error) -> String {
        if let api = error as? PipChatAPIError {
            return api.description
        }
        return String(describing: error)
    }
}
