// Pip v2 · P4·3 Live Paired Compare, MLX Lessons & Human-Gated Profile Promotion Store.
//
// Owns live `/v1/labs/compare/*`, `/v1/labs/lessons/*`, and `/v1/labs/profiles|promote|rollback`
// state at the ChatStore level so SSE job streams, held-out evaluations, lessons, and active
// profile lineage survive Labs tab switches.

import Combine
import Foundation
import PipSchema
import SwiftUI

@MainActor
public final class PipComparePromotionStore: ObservableObject {
    // MARK: - Connection & provenance

    @Published public private(set) var isConnected: Bool = false
    @Published public private(set) var capabilities: LabCapabilities?
    @Published public private(set) var defaultModelId: String = ""
    @Published public private(set) var availableModels: [String] = []

    // MARK: - Paired Compare setup & state

    @Published public var compareTitle: String = "Held-Out Paired Compare"
    @Published public var selectedModelId: String = ""
    @Published public var selectedSplit: String = "held_out"
    @Published public var selectedProvenanceMode: String = "live_mlx"
    @Published public var seed: Int = 42
    @Published public var armBKind: String = "rag"
    @Published public var armBLabel: String = "Base + RAG"
    @Published public var selectedAdapterId: String = ""
    @Published public var selectedAdapterScale: Double = 1.0
    @Published public var selectedRagCollectionId: String = ""
    @Published public var armBTemperature: Double = 0.0
    @Published public var armBTopP: Double = 1.0
    @Published public var armBMaxTokens: Int = 128
    @Published public var promptItems: [LabComparePromptItem] = PipComparePromotionStore.defaultCompareItems()

    @Published public private(set) var evaluations: [LabCompareEvaluationSummary] = []
    @Published public private(set) var selectedEvaluation: LabCompareEvaluationRecord?
    @Published public private(set) var isRunningCompare: Bool = false
    @Published public private(set) var activeCompareJobId: String?
    @Published public private(set) var compareCompletedItems: Int = 0
    @Published public private(set) var compareTotalItems: Int = 0
    @Published public private(set) var compareProgressMessage: String = ""

    // MARK: - Interactive MLX Lessons state

    @Published public private(set) var lessons: [LabLessonDescriptor] = []
    @Published public var selectedLessonId: String = "logit_lens_layer_emergence"
    @Published public var selectedLessonMode: String = "live_mlx"
    @Published public var lessonPromptOverride: String = ""
    @Published public private(set) var isRunningLesson: Bool = false
    @Published public private(set) var latestLessonResult: LabLessonRunResult?
    @Published public private(set) var lessonResultsById: [String: LabLessonRunResult] = [:]

    // MARK: - Profile Promotion & 1-Click Rollback state

    @Published public var profileName: String = "active_chat"
    @Published public private(set) var activeProfile: LabActiveProfileSnapshot?
    @Published public private(set) var profileVersion: Int = 0
    @Published public private(set) var canRollback: Bool = false
    @Published public private(set) var lineage: [LabActiveProfileSnapshot] = []
    @Published public private(set) var eligibleEvaluations: [LabCompareEvaluationSummary] = []

    @Published public var selectedEvaluationIdForPromotion: String = ""
    @Published public var reviewerName: String = ""
    @Published public var humanConfirmed: Bool = false
    @Published public var approvalNote: String = ""
    @Published public var allowNoGain: Bool = false
    @Published public private(set) var isPromoting: Bool = false
    @Published public private(set) var isRollingBack: Bool = false

    // MARK: - Status & errors

    @Published public private(set) var statusMessage: String?
    @Published public private(set) var errorMessage: String?

    private weak var transport: PipLabsTransport?
    private var sseTask: Task<Void, Never>?
    private var onProfileApplied: ((LabActiveProfileSnapshot) -> Void)?

    public init(transport: PipLabsTransport? = nil) {
        self.transport = transport
        self.isConnected = transport != nil
    }

    deinit {
        sseTask?.cancel()
    }

    // MARK: - Wiring

    public func attachTransport(
        _ transport: PipLabsTransport?,
        fallbackModels: [String] = [],
        refreshNow: Bool = false
    ) {
        self.transport = transport
        self.isConnected = transport != nil
        if !fallbackModels.isEmpty {
            self.availableModels = fallbackModels
            if selectedModelId.isEmpty {
                selectedModelId = fallbackModels.first ?? ""
            }
        }
        if transport == nil {
            sseTask?.cancel()
            sseTask = nil
            isRunningCompare = false
            activeCompareJobId = nil
            return
        }
        if refreshNow {
            Task { [weak self] in
                await self?.refreshAll()
            }
        }
    }

    public func updateCapabilities(_ caps: LabCapabilities?) {
        self.capabilities = caps
        if let loaded = caps?.loadedMlxModel, !loaded.isEmpty {
            defaultModelId = loaded
            if selectedModelId.isEmpty {
                selectedModelId = loaded
            }
        } else if let active = caps?.activeModel, !active.isEmpty {
            defaultModelId = active
            if selectedModelId.isEmpty {
                selectedModelId = active
            }
        }
    }

    public func setOnProfileApplied(_ handler: @escaping (LabActiveProfileSnapshot) -> Void) {
        self.onProfileApplied = handler
    }

    public var isLiveMlxReady: Bool {
        guard isConnected else { return false }
        if let caps = capabilities {
            return caps.mlxInstalled && (caps.loadedMlxModel != nil || !caps.localMlxModels.isEmpty || !resolvedModelId.isEmpty)
        }
        return lessons.contains(where: { $0.liveAvailable })
    }

    public var resolvedModelId: String {
        if !selectedModelId.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return selectedModelId.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        if !defaultModelId.isEmpty {
            return defaultModelId
        }
        return availableModels.first ?? ""
    }

    public var provenanceDisclosureLabel: String {
        guard isConnected else {
            return "Offline Sample Preview"
        }
        if selectedProvenanceMode == "numpy_reference" {
            return "NumPy Reference Mode"
        }
        return isLiveMlxReady ? "Live MLX Ready" : "Live MLX Unavailable (Reference Only)"
    }

    public func dismissMessages() {
        statusMessage = nil
        errorMessage = nil
    }

    // MARK: - Refresh all P4·3 surfaces

    public func refreshAll() async {
        guard transport != nil else { return }
        async let evalsTask: Void = refreshEvaluations()
        async let lessonsTask: Void = refreshLessons()
        async let profilesTask: Void = refreshProfiles()
        _ = await (evalsTask, lessonsTask, profilesTask)
    }

    public func refreshEvaluations(split: String? = nil) async {
        guard let transport else { return }
        do {
            let response = try await transport.listCompareEvaluations(split: split)
            evaluations = response.evaluations
            if selectedEvaluation == nil, let first = evaluations.first {
                await selectEvaluation(id: first.evaluationId)
            }
            if selectedEvaluationIdForPromotion.isEmpty,
               let firstEligible = evaluations.first(where: { $0.isPromotionEligible }) {
                selectedEvaluationIdForPromotion = firstEligible.evaluationId
            }
        } catch {
            errorMessage = "Could not load compare evaluations: \(Self.describeError(error))"
        }
    }

    public func selectEvaluation(id: String) async {
        guard let transport, !id.isEmpty else { return }
        do {
            let record = try await transport.fetchCompareEvaluation(id: id)
            selectedEvaluation = record
            if record.isPromotionEligible {
                selectedEvaluationIdForPromotion = record.evaluationId
            }
        } catch {
            errorMessage = "Could not load evaluation \(id): \(Self.describeError(error))"
        }
    }

    public func refreshLessons() async {
        guard let transport else { return }
        do {
            let model = resolvedModelId.isEmpty ? nil : resolvedModelId
            let response = try await transport.listLessons(modelId: model)
            lessons = response.lessons
            if let def = response.defaultModelId, !def.isEmpty {
                defaultModelId = def
                if selectedModelId.isEmpty {
                    selectedModelId = def
                }
            }
            if !lessons.contains(where: { $0.lessonId == selectedLessonId }),
               let first = lessons.first {
                selectedLessonId = first.lessonId
            }
        } catch {
            errorMessage = "Could not load lessons catalog: \(Self.describeError(error))"
        }
    }

    public func refreshProfiles() async {
        guard let transport else { return }
        do {
            let response = try await transport.fetchProfiles(profileName: profileName)
            activeProfile = response.activeProfile
            profileVersion = response.version
            canRollback = response.canRollback
            lineage = response.lineage
            eligibleEvaluations = response.eligibleEvaluations
            if selectedEvaluationIdForPromotion.isEmpty,
               let first = response.eligibleEvaluations.first {
                selectedEvaluationIdForPromotion = first.evaluationId
            }
        } catch {
            errorMessage = "Could not load profile lineage: \(Self.describeError(error))"
        }
    }

    // MARK: - Live Paired Compare execution

    @discardableResult
    public func startCompare(
        items overrideItems: [LabComparePromptItem]? = nil,
        synchronous: Bool = false
    ) async -> LabCompareEvaluationRecord? {
        guard let transport else {
            errorMessage = "Daemon is offline — cannot run live paired compare."
            return nil
        }
        let itemsToRun = overrideItems ?? promptItems
        guard !itemsToRun.isEmpty else {
            errorMessage = "Add at least one prompt item before starting a paired compare."
            return nil
        }

        dismissMessages()
        isRunningCompare = true
        compareCompletedItems = 0
        compareTotalItems = itemsToRun.count
        compareProgressMessage = "Starting paired compare…"

        let model = resolvedModelId.isEmpty ? "numpy-reference" : resolvedModelId
        let armA = LabCompareArmConfig(
            armId: "arm_a",
            label: "Base",
            kind: "base",
            modelId: model,
            adapterScale: 0.0,
            temperature: 0.0,
            topP: 1.0,
            maxTokens: armBMaxTokens
        )
        let armB = LabCompareArmConfig(
            armId: "arm_b",
            label: armBLabel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "Candidate" : armBLabel,
            kind: armBKind,
            modelId: model,
            adapterId: armBKind == "adapter" && !selectedAdapterId.isEmpty ? selectedAdapterId : nil,
            adapterScale: armBKind == "adapter" ? selectedAdapterScale : 1.0,
            ragCollectionId: armBKind == "rag" && !selectedRagCollectionId.isEmpty
                ? selectedRagCollectionId : nil,
            temperature: armBTemperature,
            topP: armBTopP,
            maxTokens: armBMaxTokens
        )

        let request = LabCompareRunRequest(
            title: compareTitle.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? "Paired Compare" : compareTitle,
            modelId: model,
            split: selectedSplit,
            provenanceMode: selectedProvenanceMode,
            seed: seed,
            armA: armA,
            armB: armB,
            items: itemsToRun,
            synchronous: synchronous
        )

        do {
            let started = try await transport.startCompareRun(request)
            activeCompareJobId = started.jobId
            selectedEvaluation = started.evaluation

            if started.evaluation.status == "completed" || started.evaluation.status == "failed" {
                isRunningCompare = false
                compareCompletedItems = started.evaluation.items.count
                compareProgressMessage = started.evaluation.summary?.verdictReason ?? started.evaluation.status
                await refreshEvaluations()
                await refreshProfiles()
                if started.evaluation.isPromotionEligible {
                    selectedEvaluationIdForPromotion = started.evaluation.evaluationId
                }
                statusMessage = "Compare finished (\(started.evaluation.provenanceLabel)): \(started.evaluation.summary?.verdict ?? started.evaluation.status)."
                return started.evaluation
            }

            // Stream background job progress over SSE
            sseTask?.cancel()
            let jobId = started.jobId
            let evalId = started.evaluationId
            sseTask = Task { [weak self] in
                guard let self, let liveTransport = self.transport else { return }
                do {
                    for try await event in liveTransport.streamJobEvents(jobId: jobId) {
                        if Task.isCancelled { break }
                        if event.event == "item_completed" {
                            let doneValue = event.data["completed_items"] ?? event.data["index"]
                            if case .int(let done)? = doneValue {
                                self.compareCompletedItems = done
                            } else if case .double(let done)? = doneValue {
                                self.compareCompletedItems = Int(done)
                            }
                            if case .int(let total)? = event.data["total"], total > 0 {
                                self.compareTotalItems = total
                            } else if case .double(let total)? = event.data["total"], total > 0 {
                                self.compareTotalItems = Int(total)
                            }
                            self.compareProgressMessage =
                                "Completed \(self.compareCompletedItems)/\(self.compareTotalItems) paired items…"
                        } else if event.event == "completed"
                            || event.event == "failed"
                            || event.event == "cancelled" {
                            break
                        }
                    }
                } catch {
                    if !Task.isCancelled {
                        self.errorMessage = "Compare event stream ended: \(Self.describeError(error))"
                    }
                }
                await self.selectEvaluation(id: evalId)
                await self.refreshEvaluations()
                await self.refreshProfiles()
                self.isRunningCompare = false
                self.activeCompareJobId = nil
                if let finalEval = self.selectedEvaluation {
                    self.compareCompletedItems = finalEval.items.count
                    self.compareProgressMessage = finalEval.summary?.verdictReason ?? finalEval.status
                    if finalEval.status == "completed" {
                        self.statusMessage =
                            "Compare finished (\(finalEval.provenanceLabel)): \(finalEval.summary?.verdict ?? "completed")."
                    } else if let err = finalEval.error {
                        self.errorMessage = err
                    }
                }
            }
            return started.evaluation
        } catch {
            isRunningCompare = false
            activeCompareJobId = nil
            errorMessage = Self.describeError(error)
            return nil
        }
    }

    public func cancelCompare() async {
        guard let transport, let jobId = activeCompareJobId else { return }
        do {
            _ = try await transport.cancelJob(id: jobId, reason: "Cancelled by user")
            sseTask?.cancel()
            isRunningCompare = false
            activeCompareJobId = nil
            compareProgressMessage = "Cancelled"
            statusMessage = "Paired compare job cancelled."
        } catch {
            errorMessage = "Cancel failed: \(Self.describeError(error))"
        }
    }

    // MARK: - Interactive MLX Lessons execution

    @discardableResult
    public func runSelectedLesson(mode overrideMode: String? = nil) async -> LabLessonRunResult? {
        await runLesson(id: selectedLessonId, mode: overrideMode ?? selectedLessonMode)
    }

    @discardableResult
    public func runLesson(id: String, mode: String) async -> LabLessonRunResult? {
        guard let transport else {
            errorMessage = "Daemon is offline — cannot run interactive lesson."
            return nil
        }
        dismissMessages()
        isRunningLesson = true
        defer { isRunningLesson = false }

        let trimmedPrompt = lessonPromptOverride.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = LabLessonRunRequest(
            lessonId: id,
            mode: mode,
            modelId: resolvedModelId.isEmpty ? nil : resolvedModelId,
            prompt: trimmedPrompt.isEmpty ? nil : trimmedPrompt,
            adapterId: selectedAdapterId.isEmpty ? nil : selectedAdapterId,
            seed: seed
        )

        do {
            let result = try await transport.runLesson(req)
            latestLessonResult = result
            lessonResultsById[result.lessonId] = result
            statusMessage = "\(result.title) completed (\(result.provenanceLabel), \(Int(result.elapsedMs)) ms)."
            return result
        } catch {
            errorMessage = Self.describeError(error)
            return nil
        }
    }

    // MARK: - Human-Gated Atomic Promotion & 1-Click Rollback

    @discardableResult
    public func promoteSelectedEvaluation() async -> Bool {
        guard let transport else {
            errorMessage = "Daemon is offline — cannot promote profile."
            return false
        }
        let evalId = selectedEvaluationIdForPromotion.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !evalId.isEmpty else {
            errorMessage = "Select a completed held-out evaluation before promoting."
            return false
        }
        let reviewer = reviewerName.trimmingCharacters(in: .whitespacesAndNewlines)
        guard humanConfirmed, !reviewer.isEmpty else {
            errorMessage = "Explicit human confirmation and reviewer name are required before promotion."
            return false
        }

        dismissMessages()
        isPromoting = true
        defer { isPromoting = false }

        let expectedSha: String? = {
            if let sel = selectedEvaluation, sel.evaluationId == evalId, !sel.artifactSha256.isEmpty {
                return sel.artifactSha256
            }
            if let sum = eligibleEvaluations.first(where: { $0.evaluationId == evalId }),
               !sum.artifactSha256.isEmpty {
                return sum.artifactSha256
            }
            return nil
        }()

        let req = LabPromoteProfileRequest(
            profileName: profileName,
            evaluationId: evalId,
            evaluationSha256: expectedSha,
            humanConfirmed: true,
            reviewer: reviewer,
            approvalNote: approvalNote.trimmingCharacters(in: .whitespacesAndNewlines),
            allowNoGain: allowNoGain
        )

        do {
            let response = try await transport.promoteProfile(req)
            activeProfile = response.activeProfile
            profileVersion = response.version
            canRollback = response.canRollback
            humanConfirmed = false
            statusMessage = "Promoted v\(response.version) (\(response.activeProfile.modelId)) — Chat runtime updated."
            onProfileApplied?(response.activeProfile)
            await refreshProfiles()
            return true
        } catch {
            errorMessage = Self.describeError(error)
            return false
        }
    }

    @discardableResult
    public func rollback(
        toVersion targetVersion: Int? = nil,
        reason: String = "One-click rollback"
    ) async -> Bool {
        guard let transport else {
            errorMessage = "Daemon is offline — cannot rollback profile."
            return false
        }
        dismissMessages()
        isRollingBack = true
        defer { isRollingBack = false }

        let reviewer = reviewerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "operator"
            : reviewerName.trimmingCharacters(in: .whitespacesAndNewlines)
        let req = LabRollbackProfileRequest(
            profileName: profileName,
            targetVersion: targetVersion,
            reviewer: reviewer,
            reason: reason
        )

        do {
            let response = try await transport.rollbackProfile(req)
            activeProfile = response.activeProfile
            profileVersion = response.version
            canRollback = response.canRollback
            statusMessage = "Rolled back to v\(response.restoredFromVersion) (now pointer v\(response.version)) — Chat runtime reverted."
            onProfileApplied?(response.activeProfile)
            await refreshProfiles()
            return true
        } catch {
            errorMessage = Self.describeError(error)
            return false
        }
    }

    private static func describeError(_ error: Error) -> String {
        if let convertible = error as? CustomStringConvertible {
            return convertible.description
        }
        return error.localizedDescription
    }

    // MARK: - Formatting helpers (kept outside L4 views so parity checks stay clean)

    public static func formatPercent(_ value: Double) -> String {
        let rounded = Int((value * 100.0).rounded())
        return "\(rounded)%"
    }

    public static func formatSignedDelta(_ value: Double) -> String {
        let scaled = Int((value * 1000.0).rounded())
        let sign = scaled > 0 ? "+" : (scaled < 0 ? "-" : "")
        let absVal = abs(scaled)
        let whole = absVal / 1000
        let frac = absVal % 1000
        let fracStr = frac < 10 ? "00\(frac)" : (frac < 100 ? "0\(frac)" : "\(frac)")
        return "\(sign)\(whole).\(fracStr)"
    }

    public static func formatJSONCell(_ value: JSONValue?) -> String {
        guard let value else { return "—" }
        switch value {
        case .string(let s): return s
        case .int(let i):
            return String(i)
        case .double(let n):
            if n.rounded() == n, abs(n) < 1_000_000_000 {
                return String(Int(n))
            }
            let scaled = Int((n * 1000.0).rounded())
            let sign = scaled < 0 ? "-" : ""
            let absVal = abs(scaled)
            let whole = absVal / 1000
            let frac = absVal % 1000
            let fracStr = frac < 10 ? "00\(frac)" : (frac < 100 ? "0\(frac)" : "\(frac)")
            return "\(sign)\(whole).\(fracStr)"
        case .bool(let b): return b ? "yes" : "no"
        case .null: return "—"
        case .array(let items): return "[\(items.count)]"
        case .object(let dict): return "{\(dict.count)}"
        }
    }

    public static func defaultCompareItems() -> [LabComparePromptItem] {
        [
            LabComparePromptItem(
                itemId: "item_1",
                prompt: "What is 17 * 23? Reply with just the number.",
                verifier: LabCompareVerifierSpec(kind: "math", expected: "391"),
                referenceAnswer: "391",
                tags: ["arithmetic", "held_out"],
                seedOffset: 0
            ),
            LabComparePromptItem(
                itemId: "item_2",
                prompt: "Return a JSON object with key \"status\" set to \"ok\" and key \"count\" set to 2.",
                verifier: LabCompareVerifierSpec(
                    kind: "json_schema",
                    jsonSchema: [
                        "type": .string("object"),
                        "required": .array([.string("status"), .string("count")]),
                    ]
                ),
                referenceAnswer: "{\"status\": \"ok\", \"count\": 2}",
                tags: ["json", "held_out"],
                seedOffset: 1
            ),
            LabComparePromptItem(
                itemId: "item_3",
                prompt: "Name the capital city of France in one word.",
                verifier: LabCompareVerifierSpec(kind: "contains", expected: "Paris"),
                referenceAnswer: "Paris",
                tags: ["factual", "held_out"],
                seedOffset: 2
            ),
        ]
    }
}

// MARK: - Environment injection

private struct PipComparePromotionStoreKey: EnvironmentKey {
    static let defaultValue: PipComparePromotionStore? = nil
}

public extension EnvironmentValues {
    var pipComparePromotionStore: PipComparePromotionStore? {
        get { self[PipComparePromotionStoreKey.self] }
        set { self[PipComparePromotionStoreKey.self] = newValue }
    }
}
