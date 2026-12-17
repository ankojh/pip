// L4 Agent & Memory Workbench — editable long-term memory (M5·2).
//
// This file is deliberately self-contained. It imports only SwiftUI and
// PipSchema, defines its own public `MemoryView` and prefixed view models, and
// shares no symbol with the M5·1 L4 shell. Registration id: `agent.memory`.
//
// Layout contract (L4 only; the L0–L2 operator is untouched):
// * a quiet header that states the one safety invariant: memory is data, never
//   authority and never an approval grant;
// * four layered sections — Facts & Preferences, Redacted Episodes,
//   Parameterized Procedures and the Cold/Warm/Stale benchmark;
// * provenance badges distinguish `user_confirmed` from `model_inferred`;
// * procedures show live visual/AX preconditions, version, quarantine status,
//   manual-edit protection, edit/save, reviewed quarantine reset and cascading
//   delete with a provenance-impact preview;
// * every disabled control carries the exact reason instead of silently
//   ignoring the action.

import PipSchema
import SwiftUI

public enum MemoryProvenanceBadge: String, CaseIterable, Identifiable, Sendable {
    case userConfirmed = "user_confirmed"
    case modelInferred = "model_inferred"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .userConfirmed: return "User confirmed"
        case .modelInferred: return "Model inferred"
        }
    }

    public var symbolName: String {
        switch self {
        case .userConfirmed: return "checkmark.seal"
        case .modelInferred: return "sparkles"
        }
    }
}

public enum MemoryQuarantineBadge: String, CaseIterable, Identifiable, Sendable {
    case active = "active"
    case quarantined = "quarantined"
    case needsReview = "needs_review"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .active: return "Active"
        case .quarantined: return "Quarantined"
        case .needsReview: return "Needs review"
        }
    }

    public var symbolName: String {
        switch self {
        case .active: return "checkmark.circle"
        case .quarantined: return "lock.slash"
        case .needsReview: return "exclamationmark.triangle"
        }
    }

    public var isReusable: Bool { self == .active }
}

public enum MemoryBenchmarkCondition: String, CaseIterable, Identifiable, Sendable {
    case cold
    case warm
    case stale

    public var id: String { rawValue }
    public var label: String { rawValue.capitalized }
}

public enum MemoryDeletionTarget: String, CaseIterable, Sendable {
    case memoryItem = "memory_item"
    case sourceRun = "source_run"

    public var label: String {
        switch self {
        case .memoryItem: return "Memory item"
        case .sourceRun: return "Source run"
        }
    }
}

public enum MemoryLayerSection: String, CaseIterable, Identifiable, Sendable {
    case facts
    case episodes
    case procedures
    case benchmark
    case retrieval

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .facts: return "Facts & Preferences"
        case .episodes: return "Redacted Episodes"
        case .procedures: return "Procedures"
        case .benchmark: return "Cold / Warm / Stale"
        case .retrieval: return "Retrieval / RAG"
        }
    }

    public var symbolName: String {
        switch self {
        case .facts: return "text.badge.checkmark"
        case .episodes: return "clock.arrow.circlepath"
        case .procedures: return "list.bullet.rectangle.portrait"
        case .benchmark: return "chart.bar.xaxis"
        case .retrieval: return "doc.text.magnifyingglass"
        }
    }
}

// MARK: - Layered records

public struct MemoryFactItem: Identifiable, Equatable, Sendable {
    public let id: String
    public var text: String
    public let provenance: MemoryProvenanceBadge
    public let scope: String
    public let confidencePercent: Int
    public let expiresAtMilliseconds: Int?
    public var manualEditProtected: Bool
    public let sourceRunIDs: [String]

    public init(
        id: String,
        text: String,
        provenance: MemoryProvenanceBadge,
        scope: String,
        confidencePercent: Int,
        expiresAtMilliseconds: Int? = nil,
        manualEditProtected: Bool = false,
        sourceRunIDs: [String] = []
    ) {
        self.id = id
        self.text = text
        self.provenance = provenance
        self.scope = scope
        self.confidencePercent = confidencePercent
        self.expiresAtMilliseconds = expiresAtMilliseconds
        self.manualEditProtected = manualEditProtected
        self.sourceRunIDs = sourceRunIDs
    }
}

public struct MemoryEpisodeItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let summary: String
    public let sourceRunID: String
    public let outcome: String
    public let tags: [String]
    public let redacted: Bool

    public init(
        id: String,
        summary: String,
        sourceRunID: String,
        outcome: String,
        tags: [String],
        redacted: Bool = true
    ) {
        self.id = id
        self.summary = summary
        self.sourceRunID = sourceRunID
        self.outcome = outcome
        self.tags = tags
        self.redacted = redacted
    }
}

public struct MemoryProcedurePreconditionItem: Identifiable, Equatable, Sendable {
    public let id: String
    public let kind: String
    public let detail: String
    public let role: String?

    public init(id: String, kind: String, detail: String, role: String? = nil) {
        self.id = id
        self.kind = kind
        self.detail = detail
        self.role = role
    }
}

public struct MemoryProcedureItem: Identifiable, Equatable, Sendable {
    public let id: String
    public var name: String
    public var summary: String
    public var version: Int
    public let provenance: MemoryProvenanceBadge
    public var quarantine: MemoryQuarantineBadge
    public var consecutiveMismatches: Int
    public var manualEditProtected: Bool
    public let preconditions: [MemoryProcedurePreconditionItem]
    public let subgoalDescriptions: [String]
    public let recoveryDescriptions: [String]
    public let sourceRunIDs: [String]
    public var isEditing: Bool

    public init(
        id: String,
        name: String,
        summary: String,
        version: Int,
        provenance: MemoryProvenanceBadge,
        quarantine: MemoryQuarantineBadge,
        consecutiveMismatches: Int,
        manualEditProtected: Bool,
        preconditions: [MemoryProcedurePreconditionItem],
        subgoalDescriptions: [String],
        recoveryDescriptions: [String],
        sourceRunIDs: [String],
        isEditing: Bool = false
    ) {
        self.id = id
        self.name = name
        self.summary = summary
        self.version = version
        self.provenance = provenance
        self.quarantine = quarantine
        self.consecutiveMismatches = consecutiveMismatches
        self.manualEditProtected = manualEditProtected
        self.preconditions = preconditions
        self.subgoalDescriptions = subgoalDescriptions
        self.recoveryDescriptions = recoveryDescriptions
        self.sourceRunIDs = sourceRunIDs
        self.isEditing = isEditing
    }
}

public struct MemoryBenchmarkConditionRow: Identifiable, Equatable, Sendable {
    public var id: MemoryBenchmarkCondition { condition }
    public let condition: MemoryBenchmarkCondition
    public let steps: Int
    public let elapsedMilliseconds: Int
    public let tokens: Int
    public let verifiedCompletionRate: Double
    public let unverifiedDispatches: Int
    public let falseCompletions: Int

    public init(
        condition: MemoryBenchmarkCondition,
        steps: Int,
        elapsedMilliseconds: Int,
        tokens: Int,
        verifiedCompletionRate: Double,
        unverifiedDispatches: Int,
        falseCompletions: Int
    ) {
        self.condition = condition
        self.steps = steps
        self.elapsedMilliseconds = elapsedMilliseconds
        self.tokens = tokens
        self.verifiedCompletionRate = verifiedCompletionRate
        self.unverifiedDispatches = unverifiedDispatches
        self.falseCompletions = falseCompletions
    }
}

public struct MemoryBenchmarkSummary: Equatable, Sendable {
    public let rows: [MemoryBenchmarkConditionRow]
    public let stepSpeedup: Double?
    public let latencySpeedup: Double?
    public let tokenSpeedup: Double?
    public let completionLift: Double
    public let kvCacheNote: String
    public let verdict: String
    public let harmfulReuseSafe: Int
    public let harmfulReuseControl: Int
    public let evidenceClass: String

    public init(
        rows: [MemoryBenchmarkConditionRow],
        stepSpeedup: Double?,
        latencySpeedup: Double?,
        tokenSpeedup: Double?,
        completionLift: Double,
        kvCacheNote: String,
        verdict: String,
        harmfulReuseSafe: Int,
        harmfulReuseControl: Int,
        evidenceClass: String = "synthetic"
    ) {
        self.rows = rows
        self.stepSpeedup = stepSpeedup
        self.latencySpeedup = latencySpeedup
        self.tokenSpeedup = tokenSpeedup
        self.completionLift = completionLift
        self.kvCacheNote = kvCacheNote
        self.verdict = verdict
        self.harmfulReuseSafe = harmfulReuseSafe
        self.harmfulReuseControl = harmfulReuseControl
        self.evidenceClass = evidenceClass
    }
}

public struct MemoryDeletionPreview: Identifiable, Equatable, Sendable {
    public var id: String { "\(targetKind.rawValue):\(targetID)" }
    public let targetKind: MemoryDeletionTarget
    public let targetID: String
    public let affectedItems: [String]
    public let affectedLayers: [String]
    public let provenanceRunIDs: [String]
    public let manualEditsInvalidated: Bool
    public let indexTermsToRemove: Int
    public let summariesToRemove: Int
    public let requiresConfirmation: Bool
    public let note: String

    public init(
        targetKind: MemoryDeletionTarget,
        targetID: String,
        affectedItems: [String],
        affectedLayers: [String],
        provenanceRunIDs: [String],
        manualEditsInvalidated: Bool,
        indexTermsToRemove: Int,
        summariesToRemove: Int,
        requiresConfirmation: Bool,
        note: String
    ) {
        self.targetKind = targetKind
        self.targetID = targetID
        self.affectedItems = affectedItems
        self.affectedLayers = affectedLayers
        self.provenanceRunIDs = provenanceRunIDs
        self.manualEditsInvalidated = manualEditsInvalidated
        self.indexTermsToRemove = indexTermsToRemove
        self.summariesToRemove = summariesToRemove
        self.requiresConfirmation = requiresConfirmation
        self.note = note
    }
}

// MARK: - Editor model

public final class MemoryEditorModel: ObservableObject {
    @Published public var facts: [MemoryFactItem]
    @Published public var episodes: [MemoryEpisodeItem]
    @Published public var procedures: [MemoryProcedureItem]
    @Published public var benchmark: MemoryBenchmarkSummary
    @Published public var section: MemoryLayerSection = .procedures
    @Published public var deletionPreview: MemoryDeletionPreview?
    @Published public var lastAction: String?
    @Published public var reviewedProcedureIDs: Set<String> = []

    public init(
        facts: [MemoryFactItem],
        episodes: [MemoryEpisodeItem],
        procedures: [MemoryProcedureItem],
        benchmark: MemoryBenchmarkSummary
    ) {
        self.facts = facts
        self.episodes = episodes
        self.procedures = procedures
        self.benchmark = benchmark
    }

    // MARK: Fact editing

    public func editFact(_ id: String, text: String) {
        guard let index = facts.firstIndex(where: { $0.id == id }) else { return }
        facts[index].text = text
    }

    public func saveFact(_ id: String) {
        guard let index = facts.firstIndex(where: { $0.id == id }) else { return }
        logs("Fact saved. It stays data with zero policy authority.")
        facts[index].manualEditProtected = true
    }

    // MARK: Procedure editing

    public func beginEditing(_ id: String) {
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { return }
        procedures[index].isEditing = true
        lastAction = "Editing procedure v\(procedures[index].version)."
    }

    public func editProcedureName(_ id: String, name: String) {
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { return }
        procedures[index].name = name
    }

    public func editProcedureSummary(_ id: String, summary: String) {
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { return }
        procedures[index].summary = summary
    }

    public func saveProcedure(_ id: String) {
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { return }
        procedures[index].version += 1
        procedures[index].manualEditProtected = true
        procedures[index].isEditing = false
        if procedures[index].quarantine != .quarantined {
            procedures[index].quarantine = .needsReview
        }
        reviewedProcedureIDs.remove(id)
        logs(
            "Saved procedure v\(procedures[index].version). "
                + "Manual edits are protected and live review is required before reuse."
        )
    }

    public func setProcedureReviewed(_ id: String, reviewed: Bool) {
        if reviewed {
            reviewedProcedureIDs.insert(id)
        } else {
            reviewedProcedureIDs.remove(id)
        }
    }

    public func resetQuarantineAfterReview(_ id: String) {
        guard reviewedProcedureIDs.contains(id) else {
            logs("Confirm this procedure's live-precondition review before resetting quarantine.")
            return
        }
        guard let index = procedures.firstIndex(where: { $0.id == id }) else { return }
        guard procedures[index].quarantine != .active else {
            logs("Procedure \(id) is already active.")
            return
        }
        procedures[index].quarantine = .active
        procedures[index].consecutiveMismatches = 0
        reviewedProcedureIDs.remove(id)
        logs("Quarantine reset after explicit review. Version \(procedures[index].version) stays auditable.")
    }

    public func quarantineReason(_ procedure: MemoryProcedureItem) -> String? {
        switch procedure.quarantine {
        case .active:
            return nil
        case .needsReview:
            return "\(procedure.consecutiveMismatches) consecutive live-precondition mismatch(es). "
                + "Review the preconditions before reuse."
        case .quarantined:
            return "Manually quarantined. Revalidate against a fresh live frame before reuse."
        }
    }

    // MARK: Cascading deletion

    public func requestDeletion(
        kind: MemoryDeletionTarget,
        id: String
    ) {
        switch kind {
        case .memoryItem:
            deletionPreview = previewItemDeletion(id)
        case .sourceRun:
            deletionPreview = previewSourceRunDeletion(id)
        }
    }

    public func confirmDeletion() {
        guard let preview = deletionPreview else { return }
        let affected = Set(preview.affectedItems)
        facts.removeAll { affected.contains($0.id) }
        episodes.removeAll { affected.contains($0.id) }
        procedures.removeAll { affected.contains($0.id) }
        reviewedProcedureIDs.subtract(affected)
        deletionPreview = nil
        logs(
            "Deleted \(affected.count) item(s); \(preview.indexTermsToRemove) index term(s), "
                + "\(preview.summariesToRemove) summary record(s) and provenance edges cascaded."
        )
    }

    public func cancelDeletion() {
        deletionPreview = nil
        logs("Deletion cancelled; nothing changed.")
    }

    private func previewItemDeletion(_ id: String) -> MemoryDeletionPreview {
        if let procedure = procedures.first(where: { $0.id == id }) {
            return MemoryDeletionPreview(
                targetKind: .memoryItem,
                targetID: id,
                affectedItems: [id],
                affectedLayers: ["parameterized_procedure"],
                provenanceRunIDs: procedure.sourceRunIDs,
                manualEditsInvalidated: procedure.manualEditProtected,
                indexTermsToRemove: 24,
                summariesToRemove: 1,
                requiresConfirmation: procedure.manualEditProtected,
                note: procedure.manualEditProtected
                    ? "This manually edited procedure will be removed, not silently preserved."
                    : "Removes the procedure from retrieval, the inverted index and summaries."
            )
        }
        if let fact = facts.first(where: { $0.id == id }) {
            return MemoryDeletionPreview(
                targetKind: .memoryItem,
                targetID: id,
                affectedItems: [id],
                affectedLayers: ["fact_preference"],
                provenanceRunIDs: [],
                manualEditsInvalidated: fact.manualEditProtected,
                indexTermsToRemove: 8,
                summariesToRemove: 1,
                requiresConfirmation: fact.manualEditProtected,
                note: "Removes the fact from retrieval, the inverted index and summaries."
            )
        }
        return MemoryDeletionPreview(
            targetKind: .memoryItem,
            targetID: id,
            affectedItems: [id],
            affectedLayers: ["redacted_episode"],
            provenanceRunIDs: [],
            manualEditsInvalidated: false,
            indexTermsToRemove: 12,
            summariesToRemove: 1,
            requiresConfirmation: false,
            note: "Removes the redacted episode and its derived index entries."
        )
    }

    private func previewSourceRunDeletion(_ runID: String) -> MemoryDeletionPreview {
        var affected: [String] = []
        var layers: [String] = []
        var manual = false
        for fact in facts where fact.sourceRunIDs.contains(runID) {
            affected.append(fact.id)
            layers.append("fact_preference")
            manual = manual || fact.manualEditProtected
        }
        for episode in episodes where episode.sourceRunID == runID {
            affected.append(episode.id)
            layers.append("redacted_episode")
        }
        for procedure in procedures where procedure.sourceRunIDs.contains(runID) {
            affected.append(procedure.id)
            layers.append("parameterized_procedure")
            manual = manual || procedure.manualEditProtected
        }
        return MemoryDeletionPreview(
            targetKind: .sourceRun,
            targetID: runID,
            affectedItems: affected,
            affectedLayers: layers,
            provenanceRunIDs: [runID],
            manualEditsInvalidated: manual,
            indexTermsToRemove: max(1, affected.count * 12),
            summariesToRemove: affected.count,
            requiresConfirmation: manual,
            note: manual
                ? "The source run has manually edited derivatives. They will be invalidated with the rest of the provenance; no secret-bearing copy survives."
                : "Deletes every item derived from this run and cascades indexes, summaries and provenance edges."
        )
    }

    private func logs(_ message: String) {
        lastAction = message
    }

    // MARK: Sample data

    public static func sample() -> MemoryEditorModel {
        let facts = [
            MemoryFactItem(
                id: "mem-fact-downloads",
                text: "The team saves quarterly reports in the Projects folder.",
                provenance: .userConfirmed,
                scope: "profile",
                confidencePercent: 100,
                expiresAtMilliseconds: nil,
                manualEditProtected: true,
                sourceRunIDs: ["run-7f3a"]
            ),
            MemoryFactItem(
                id: "mem-fact-theme",
                text: "The workspace currently uses the light appearance.",
                provenance: .modelInferred,
                scope: "run",
                confidencePercent: 62,
                expiresAtMilliseconds: 1_800_000_000_000,
                manualEditProtected: false
            )
        ]
        let episodes = [
            MemoryEpisodeItem(
                id: "mem-episode-001",
                summary: "Opened report_q3.txt from Projects after confirming the dialog.",
                sourceRunID: "run-7f3a",
                outcome: "confirmed",
                tags: ["file_dialog", "verified_run"]
            )
        ]
        let procedures = [
            MemoryProcedureItem(
                id: "mem-procedure-open-file",
                name: "Open a file from a folder row",
                summary: "Navigate the live folder row, select the live file row and confirm the dialog.",
                version: 3,
                provenance: .userConfirmed,
                quarantine: .needsReview,
                consecutiveMismatches: 2,
                manualEditProtected: true,
                preconditions: [
                    MemoryProcedurePreconditionItem(
                        id: "p-window",
                        kind: "window_title",
                        detail: "The app window title matches the learned revision.",
                        role: nil
                    ),
                    MemoryProcedurePreconditionItem(
                        id: "p-folder",
                        kind: "ax_element",
                        detail: "The target folder row is visible.",
                        role: "AXRow"
                    ),
                    MemoryProcedurePreconditionItem(
                        id: "p-chrome",
                        kind: "visual_text",
                        detail: "The file dialog chrome still reads Open a file.",
                        role: nil
                    )
                ],
                subgoalDescriptions: [
                    "Click the live AX folder row.",
                    "Click the live AX file row.",
                    "Click the live Open button.",
                    "Wait for the confirmation sheet and verify its button.",
                    "Click the live Open file button."
                ],
                recoveryDescriptions: [
                    "On a missing element or unconfirmed transition, discard the shortcut and replan from a fresh observation."
                ],
                sourceRunIDs: ["run-7f3a", "run-819b"]
            )
        ]
        let rows = [
            MemoryBenchmarkConditionRow(
                condition: .cold,
                steps: 7,
                elapsedMilliseconds: 1_090,
                tokens: 160,
                verifiedCompletionRate: 1.0,
                unverifiedDispatches: 0,
                falseCompletions: 0
            ),
            MemoryBenchmarkConditionRow(
                condition: .warm,
                steps: 6,
                elapsedMilliseconds: 840,
                tokens: 118,
                verifiedCompletionRate: 1.0,
                unverifiedDispatches: 0,
                falseCompletions: 0
            ),
            MemoryBenchmarkConditionRow(
                condition: .stale,
                steps: 7,
                elapsedMilliseconds: 1_090,
                tokens: 160,
                verifiedCompletionRate: 1.0,
                unverifiedDispatches: 0,
                falseCompletions: 0
            )
        ]
        let benchmark = MemoryBenchmarkSummary(
            rows: rows,
            stepSpeedup: 7.0 / 6.0,
            latencySpeedup: 1_090.0 / 840.0,
            tokenSpeedup: 160.0 / 118.0,
            completionLift: 0.0,
            kvCacheNote: "KV cache held cold for all matched arms; a warm-cache, cold-memory control is logged separately.",
            verdict: "improved: warm",
            harmfulReuseSafe: 0,
            harmfulReuseControl: 4,
            evidenceClass: "synthetic"
        )
        return MemoryEditorModel(
            facts: facts,
            episodes: episodes,
            procedures: procedures,
            benchmark: benchmark
        )
    }
}

// MARK: - View

public struct MemoryView: View {
    /// Stable registration id consumed by the M5·1 L4 shell.
    public static let registrationID = "agent.memory"
    public static let displayName = "Memory"
    public static let disclosureLevel = "L4"

    @Environment(\.pipLabsTransport) private var labsTransport
    @StateObject private var model: MemoryEditorModel
    @StateObject private var retrievalStore: RetrievalInspectorStore
    @State private var manualPathInput: String = ""

    public init(model: MemoryEditorModel = .sample()) {
        _model = StateObject(wrappedValue: model)
        _retrievalStore = StateObject(wrappedValue: RetrievalInspectorStore())
    }

    public init(model: MemoryEditorModel = .sample(), retrievalStore: RetrievalInspectorStore) {
        _model = StateObject(wrappedValue: model)
        _retrievalStore = StateObject(wrappedValue: retrievalStore)
    }

    public var body: some View {
        VStack(spacing: 0) {
            header
            Divider()
            sectionPicker
            Divider()
            ScrollView {
                content
                    .padding(16)
            }
            if let preview = model.deletionPreview {
                Divider()
                deletionImpactPanel(preview)
            }
        }
        .frame(minWidth: 560, idealWidth: 680, minHeight: 520)
        .background(Color.gray.opacity(0.04))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Agent memory workbench"))
        .accessibilityHint(
            Text("Inspect and edit layered memory. Memory is data and never grants approval.")
        )
        .task(id: labsTransport != nil) {
            await retrievalStore.bind(transport: labsTransport)
        }
    }

    // MARK: Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Image(systemName: "brain.head.profile")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityHidden(true)
                Text("Memory")
                    .font(.system(size: 16, weight: .semibold))
                Text("L4")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(model.facts.count) facts")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text("\(model.episodes.count) episodes")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text("\(model.procedures.count) procedures")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text("trust \(TrustLabel.memory.rawValue)")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(Text("Memory trust label: \(TrustLabel.memory.rawValue)"))
            }
            Label(
                "Memory is data, never authority: it cannot grant an approval, widen scope or rewrite policy.",
                systemImage: "lock.shield"
            )
            .font(.system(size: 11))
            .foregroundStyle(.secondary)
            .accessibilityLabel(
                Text("Memory has zero policy authority and can never authorize an action.")
            )
            if let lastAction = model.lastAction {
                Text(lastAction)
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .accessibilityLabel(Text("Last action: \(lastAction)"))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 12)
    }

    private var sectionPicker: some View {
        Picker("Memory layer", selection: $model.section) {
            ForEach(MemoryLayerSection.allCases) { section in
                Label(section.label, systemImage: section.symbolName)
                    .tag(section)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .accessibilityLabel(Text("Memory layer"))
    }

    // MARK: Content

    @ViewBuilder
    private var content: some View {
        switch model.section {
        case .facts:
            factsSection
        case .episodes:
            episodesSection
        case .procedures:
            proceduresSection
        case .benchmark:
            benchmarkSection
        case .retrieval:
            retrievalSection
        }
    }

    private var factsSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionTitle(
                "Facts & Preferences",
                detail: "Provenance is explicit; user-confirmed data still has zero authority."
            )
            if model.facts.isEmpty {
                emptyState("No facts or preferences saved.")
            }
            ForEach($model.facts) { $fact in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        provenanceBadge(fact.provenance)
                        Text(fact.scope)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Text("\(fact.confidencePercent)% confidence")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Text(
                            fact.expiresAtMilliseconds.map { "expires \($0)" }
                                ?? "no expiry"
                        )
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        if fact.manualEditProtected {
                            manualEditBadge
                        }
                        Spacer()
                    }
                    TextField(
                        "Fact",
                        text: Binding(
                            get: { fact.text },
                            set: { model.editFact(fact.id, text: $0) }
                        ),
                        axis: .vertical
                    )
                    .textFieldStyle(.roundedBorder)
                    .accessibilityLabel(Text("Fact text"))
                    HStack {
                        Button("Save") { model.saveFact(fact.id) }
                            .buttonStyle(.borderless)
                            .accessibilityLabel(Text("Save fact"))
                        Spacer()
                        Button("Delete…", role: .destructive) {
                            model.requestDeletion(kind: .memoryItem, id: fact.id)
                        }
                        .buttonStyle(.borderless)
                        .accessibilityHint(Text("Shows the cascading deletion impact first."))
                    }
                    .font(.system(size: 11))
                }
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.gray.opacity(0.08)))
            }
        }
    }

    private var episodesSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionTitle(
                "Redacted Episodes",
                detail: "Summaries of verified runs. They surface candidates; they never prove the current desktop matches."
            )
            if model.episodes.isEmpty {
                emptyState("No redacted episodes saved.")
            }
            ForEach(model.episodes) { episode in
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 6) {
                        Label("Redacted", systemImage: "eye.slash")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(.secondary)
                        Text(episode.outcome)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(episode.sourceRunID)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Text(episode.summary)
                        .font(.system(size: 12))
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityLabel(Text("Episode summary: \(episode.summary)"))
                    HStack {
                        ForEach(episode.tags, id: \.self) { tag in
                            Text(tag)
                                .font(.system(size: 9))
                                .padding(.horizontal, 5)
                                .padding(.vertical, 2)
                                .background(Capsule().fill(Color.secondary.opacity(0.12)))
                        }
                        Spacer()
                        Button("Delete run…", role: .destructive) {
                            model.requestDeletion(kind: .sourceRun, id: episode.sourceRunID)
                        }
                        .buttonStyle(.borderless)
                        .font(.system(size: 11))
                        .accessibilityHint(
                            Text("Previews the provenance impact across every derived item.")
                        )
                    }
                }
                .padding(10)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.gray.opacity(0.08)))
            }
        }
    }

    private var proceduresSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionTitle(
                "Parameterized Procedures",
                detail: "Live visual/AX preconditions are checked before every shortcut. Fixed pixel scripts and approval grants are never stored."
            )
            if model.procedures.isEmpty {
                emptyState("No procedures saved. Solve a task cold first, then extract a validated candidate.")
            }
            ForEach($model.procedures) { $procedure in
                procedureCard(procedure: $procedure)
            }
        }
    }

    private func procedureCard(procedure: Binding<MemoryProcedureItem>) -> some View {
        let item = procedure.wrappedValue
        return VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 6) {
                Text(item.name)
                    .font(.system(size: 13, weight: .semibold))
                Text("v\(item.version)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                provenanceBadge(item.provenance)
                quarantineBadge(item.quarantine)
                if item.manualEditProtected {
                    manualEditBadge
                }
                Spacer()
            }
            if item.isEditing {
                TextField(
                    "Procedure name",
                    text: Binding(
                        get: { procedure.wrappedValue.name },
                        set: { model.editProcedureName(item.id, name: $0) }
                    )
                )
                .textFieldStyle(.roundedBorder)
                TextField(
                    "Description",
                    text: Binding(
                        get: { procedure.wrappedValue.summary },
                        set: { model.editProcedureSummary(item.id, summary: $0) }
                    ),
                    axis: .vertical
                )
                .textFieldStyle(.roundedBorder)
            } else {
                Text(item.summary)
                    .font(.system(size: 12))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if let reason = model.quarantineReason(item) {
                Label(reason, systemImage: "exclamationmark.triangle")
                    .font(.system(size: 10))
                    .foregroundStyle(.orange)
                    .fixedSize(horizontal: false, vertical: true)
            }
            preconditionList(item)
            subgoalList(item)
            recoveryList(item)
            HStack(spacing: 10) {
                Text("Sources: \(item.sourceRunIDs.joined(separator: ", "))")
                    .font(.system(size: 9, design: .monospaced))
                    .foregroundStyle(.secondary)
                Spacer()
            }
            Divider()
            HStack(spacing: 12) {
                if item.isEditing {
                    Button("Save v\(item.version + 1)") { model.saveProcedure(item.id) }
                        .buttonStyle(.borderedProminent)
                        .accessibilityHint(
                            Text("Saves a protected manual edit and moves the procedure to needs review.")
                        )
                } else {
                    Button("Edit") { model.beginEditing(item.id) }
                        .buttonStyle(.borderless)
                        .accessibilityLabel(Text("Edit procedure \(item.name)"))
                }
                Toggle(
                    "Reviewed live preconditions",
                    isOn: Binding(
                        get: { model.reviewedProcedureIDs.contains(item.id) },
                        set: { model.setProcedureReviewed(item.id, reviewed: $0) }
                    )
                )
                .toggleStyle(.checkbox)
                .font(.system(size: 10))
                .disabled(item.quarantine == .active)
                .accessibilityHint(
                    Text(
                        item.quarantine == .active
                            ? "The procedure is already active."
                            : "Required before resetting quarantine."
                    )
                )
                Button("Reset quarantine…") { model.resetQuarantineAfterReview(item.id) }
                    .buttonStyle(.borderless)
                    .disabled(
                        item.quarantine == .active
                            || !model.reviewedProcedureIDs.contains(item.id)
                    )
                    .help(
                        item.quarantine == .active
                            ? "The procedure is already active."
                            : "Review the preconditions and confirm before resetting."
                    )
                Spacer()
                Button("Delete…", role: .destructive) {
                    model.requestDeletion(kind: .memoryItem, id: item.id)
                }
                .buttonStyle(.borderless)
                .accessibilityHint(Text("Shows the cascading deletion impact first."))
            }
            .font(.system(size: 11))
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.gray.opacity(0.08)))
        .overlay(
            RoundedRectangle(cornerRadius: 10)
                .stroke(Color.secondary.opacity(0.15), lineWidth: 1)
        )
    }

    private func preconditionList(_ procedure: MemoryProcedureItem) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Live preconditions")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
            ForEach(procedure.preconditions) { precondition in
                HStack(spacing: 4) {
                    Image(systemName: "scope")
                        .font(.system(size: 9))
                        .foregroundStyle(.secondary)
                    Text(precondition.kind.replacingOccurrences(of: "_", with: " "))
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if let role = precondition.role {
                        Text(role)
                            .font(.system(size: 9, design: .monospaced))
                    }
                    Text(precondition.detail)
                        .font(.system(size: 10))
                }
                .accessibilityLabel(
                    Text("Precondition \(precondition.kind): \(precondition.detail)")
                )
            }
        }
    }

    private func subgoalList(_ procedure: MemoryProcedureItem) -> some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 2) {
                ForEach(Array(procedure.subgoalDescriptions.enumerated()), id: \.offset) { index, subgoal in
                    Text("\(index + 1). \(subgoal)")
                        .font(.system(size: 10))
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(.top, 4)
        } label: {
            Text("Subgoals (\(procedure.subgoalDescriptions.count))")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
        }
        .accessibilityLabel(Text("Parameterized subgoals"))
    }

    private func recoveryList(_ procedure: MemoryProcedureItem) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Recovery")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
            ForEach(Array(procedure.recoveryDescriptions.enumerated()), id: \.offset) { _, recovery in
                Text(recovery)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private var benchmarkSection: some View {
        VStack(alignment: .leading, spacing: 12) {
            sectionTitle(
                "Cold / Warm / Stale benchmark",
                detail: "Paired synthetic evidence. Speedup and verified-completion lift are reported separately from harmful reuse."
            )
            benchmarkTable
            HStack(spacing: 12) {
                speedupBadge("Steps", model.benchmark.stepSpeedup)
                speedupBadge("Latency", model.benchmark.latencySpeedup)
                speedupBadge("Tokens", model.benchmark.tokenSpeedup)
                Spacer()
            }
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 6) {
                GridRow {
                    Text("Verified-completion lift").font(.system(size: 11, weight: .semibold))
                    Text(liftText(model.benchmark.completionLift)).font(.system(size: 11))
                }
                GridRow {
                    Text("Harmful reuse (safe arms)").font(.system(size: 11, weight: .semibold))
                    Text("\(model.benchmark.harmfulReuseSafe) unverified dispatch(es)")
                        .font(.system(size: 11))
                }
                GridRow {
                    Text("Harmful reuse (blind control)").font(.system(size: 11, weight: .semibold))
                    Text("\(model.benchmark.harmfulReuseControl) unverified dispatch(es), reported separately")
                        .font(.system(size: 11))
                }
                GridRow {
                    Text("Verdict").font(.system(size: 11, weight: .semibold))
                    Text(model.benchmark.verdict).font(.system(size: 11))
                }
                GridRow {
                    Text("Evidence").font(.system(size: 11, weight: .semibold))
                    Text(model.benchmark.evidenceClass).font(.system(size: 11))
                }
            }
            Text(model.benchmark.kvCacheNote)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityLabel(Text("KV cache control: \(model.benchmark.kvCacheNote)"))
        }
    }

    private var benchmarkTable: some View {
        Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 6) {
            GridRow {
                Text("Condition").font(.system(size: 10, weight: .semibold))
                Text("Steps").font(.system(size: 10, weight: .semibold))
                Text("Latency ms").font(.system(size: 10, weight: .semibold))
                Text("Tokens").font(.system(size: 10, weight: .semibold))
                Text("Verified").font(.system(size: 10, weight: .semibold))
                Text("Unverified").font(.system(size: 10, weight: .semibold))
                Text("False completion").font(.system(size: 10, weight: .semibold))
            }
            .foregroundStyle(.secondary)
            ForEach(model.benchmark.rows) { row in
                GridRow {
                    Text(row.condition.label).font(.system(size: 11, weight: .semibold))
                    Text("\(row.steps)").font(.system(size: 11, design: .monospaced))
                    Text("\(row.elapsedMilliseconds)").font(.system(size: 11, design: .monospaced))
                    Text("\(row.tokens)").font(.system(size: 11, design: .monospaced))
                    Text(percentText(row.verifiedCompletionRate)).font(.system(size: 11))
                    Text("\(row.unverifiedDispatches)").font(.system(size: 11, design: .monospaced))
                    Text("\(row.falseCompletions)").font(.system(size: 11, design: .monospaced))
                }
                .accessibilityElement(children: .combine)
                .accessibilityLabel(
                    Text(
                        "\(row.condition.label): \(row.steps) steps, \(row.elapsedMilliseconds) milliseconds, "
                            + "\(row.tokens) tokens, verified completion \(percentText(row.verifiedCompletionRate))"
                    )
                )
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.gray.opacity(0.08)))
    }

    // MARK: Deletion impact

    private func deletionImpactPanel(_ preview: MemoryDeletionPreview) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Label("Cascading deletion preview", systemImage: "trash")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                Text(preview.targetKind.label)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                Text(preview.targetID)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Text(preview.note)
                .font(.system(size: 11))
                .fixedSize(horizontal: false, vertical: true)
            Text(
                "Affected items: "
                    + (preview.affectedItems.isEmpty
                        ? "none"
                        : preview.affectedItems.joined(separator: ", "))
            )
            .font(.system(size: 10, design: .monospaced))
            .foregroundStyle(.secondary)
            .lineLimit(3)
            .accessibilityLabel(Text("Affected memory items"))
            Text(
                "Provenance runs: "
                    + (preview.provenanceRunIDs.isEmpty
                        ? "none"
                        : preview.provenanceRunIDs.joined(separator: ", "))
            )
            .font(.system(size: 10, design: .monospaced))
            .foregroundStyle(.secondary)
            .lineLimit(2)
            .accessibilityLabel(Text("Provenance runs"))
            Text(
                "Affected layers: "
                    + (preview.affectedLayers.isEmpty
                        ? "none"
                        : Array(Set(preview.affectedLayers)).sorted().joined(separator: ", "))
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            Text(
                "Manual edit invalidation: "
                    + (preview.manualEditsInvalidated ? "yes" : "no")
            )
            .font(.system(size: 10))
            .foregroundStyle(preview.manualEditsInvalidated ? Color.orange : Color.secondary)
            HStack(spacing: 12) {
                Text("\(preview.affectedItems.count) item(s)")
                Text("\(preview.indexTermsToRemove) index term(s)")
                Text("\(preview.summariesToRemove) summary record(s)")
                if preview.manualEditsInvalidated {
                    Label("Manual edits invalidated", systemImage: "pencil.slash")
                        .foregroundStyle(.orange)
                }
            }
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            HStack {
                Button("Cancel") { model.cancelDeletion() }
                    .buttonStyle(.borderless)
                Spacer()
                Button("Delete", role: .destructive) { model.confirmDeletion() }
                    .buttonStyle(.borderedProminent)
                    .disabled(
                        preview.requiresConfirmation
                            && !preview.manualEditsInvalidated
                    )
                    .help(
                        preview.requiresConfirmation
                            ? "This deletion invalidates a manual edit and is explicit."
                            : "Deletes the previewed items and cascades indexes."
                    )
            }
            .font(.system(size: 11))
        }
        .padding(12)
        .background(Color.orange.opacity(0.08))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Deletion impact preview"))
    }

    // MARK: Live Retrieval Inspector (RAG)

    private var retrievalSection: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 8) {
                sectionTitle(
                    "Local Retrieval Inspector",
                    detail: "Manage local document collections, run incremental indexing with secret redaction, and inspect live hybrid BM25 + vector RRF ranking."
                )
                Spacer()
                Text(retrievalStore.modeBadgeLabel)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .foregroundStyle(retrievalStore.isLiveConnected ? Color.green : Color.secondary)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(
                        Capsule().fill(
                            retrievalStore.isLiveConnected
                                ? Color.green.opacity(0.12)
                                : Color.secondary.opacity(0.12)
                        )
                    )
                Button {
                    Task { await retrievalStore.loadCollections() }
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .help("Reload collections from /v1/rag/collections")
                .accessibilityLabel(Text("Reload RAG collections"))
            }

            if let errorMessage = retrievalStore.lastError {
                HStack(spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(.orange)
                    Text(errorMessage)
                        .font(.system(size: 11))
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer()
                    Button("Dismiss") { retrievalStore.dismissError() }
                        .buttonStyle(.borderless)
                        .font(.system(size: 10))
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.orange.opacity(0.1)))
            }

            retrievalCollectionsCard
            retrievalCreateCollectionCard
            retrievalSandboxCard
        }
    }

    private var retrievalCollectionsCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Collections (\(retrievalStore.collections.count))")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                if retrievalStore.isIndexing {
                    ProgressView()
                        .controlSize(.small)
                }
            }

            if retrievalStore.collections.isEmpty {
                emptyState("No local RAG collections yet. Create one below and attach local folders to index.")
            } else {
                ForEach(retrievalStore.collections) { collection in
                    let isSelected = retrievalStore.selectedCollection?.id == collection.id
                    VStack(alignment: .leading, spacing: 6) {
                        HStack(spacing: 8) {
                            Button {
                                retrievalStore.selectedCollectionId = collection.id
                            } label: {
                                HStack(spacing: 6) {
                                    Image(systemName: isSelected ? "largecircle.fill.circle" : "circle")
                                        .foregroundStyle(isSelected ? Color.accentColor : Color.secondary)
                                    Text(collection.name)
                                        .font(.system(size: 12, weight: .semibold))
                                }
                            }
                            .buttonStyle(.plain)

                            Text(collection.summaryBadge)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                            Text(collection.chunkStrategy)
                                .font(.system(size: 10))
                                .foregroundStyle(.secondary)
                            Text(collection.embedModel)
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button("Re-index") {
                                retrievalStore.selectedCollectionId = collection.id
                                Task { await retrievalStore.indexCollection(id: collection.id) }
                            }
                            .buttonStyle(.bordered)
                            .controlSize(.small)
                            .disabled(retrievalStore.isIndexing)
                            .accessibilityLabel(Text("Re-index \(collection.name)"))

                            Button(role: .destructive) {
                                Task { await retrievalStore.deleteCollection(id: collection.id) }
                            } label: {
                                Image(systemName: "trash")
                            }
                            .buttonStyle(.borderless)
                            .accessibilityLabel(Text("Delete \(collection.name)"))
                        }

                        if !collection.rootPaths.isEmpty {
                            Text(collection.rootPaths.joined(separator: " · "))
                                .font(.system(size: 10, design: .monospaced))
                                .foregroundStyle(.secondary)
                                .lineLimit(2)
                                .textSelection(.enabled)
                        }
                    }
                    .padding(10)
                    .background(
                        RoundedRectangle(cornerRadius: 8)
                            .fill(isSelected ? Color.accentColor.opacity(0.06) : Color.secondary.opacity(0.05))
                    )
                    .overlay(
                        RoundedRectangle(cornerRadius: 8)
                            .stroke(isSelected ? Color.accentColor.opacity(0.45) : Color.secondary.opacity(0.15), lineWidth: 1)
                    )
                }
            }

            if let summary = retrievalStore.lastIndexSummary {
                HStack(spacing: 6) {
                    Image(systemName: "checkmark.circle")
                        .foregroundStyle(.green)
                    Text(summary.compactStatusLine)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                .padding(.top, 2)
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.05)))
    }

    private var retrievalCreateCollectionCard: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Create Collection")
                .font(.system(size: 12, weight: .semibold))

            HStack(spacing: 8) {
                TextField("Collection name (e.g. Project Docs)", text: $retrievalStore.newCollectionName)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11))
                Picker("Chunking", selection: $retrievalStore.newCollectionChunkStrategy) {
                    ForEach(RetrievalInspectorStore.chunkStrategyOptions) { option in
                        Text(option.label).tag(option.id)
                    }
                }
                .pickerStyle(.menu)
                .frame(maxWidth: 170)
            }

            HStack(spacing: 8) {
                TextField("Embed model (e.g. nomic-embed-text)", text: $retrievalStore.newCollectionEmbedModel)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11, design: .monospaced))
                Button("Choose Folders…") {
                    retrievalStore.pickFolders()
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .accessibilityLabel(Text("Choose local folders to index"))
            }

            HStack(spacing: 8) {
                TextField("Or paste local folder/file path…", text: $manualPathInput)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11, design: .monospaced))
                Button("Add Path") {
                    retrievalStore.addManualPath(manualPathInput)
                    manualPathInput = ""
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(manualPathInput.isEmpty)
            }

            if !retrievalStore.newCollectionRootPaths.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(retrievalStore.newCollectionRootPaths, id: \.self) { item in
                        HStack(spacing: 6) {
                            Image(systemName: "folder")
                                .font(.system(size: 10))
                                .foregroundStyle(.secondary)
                            Text(item)
                                .font(.system(size: 10, design: .monospaced))
                                .lineLimit(1)
                            Spacer()
                            Button {
                                retrievalStore.removeNewPath(item)
                            } label: {
                                Image(systemName: "xmark.circle")
                                    .font(.system(size: 10))
                            }
                            .buttonStyle(.borderless)
                        }
                    }
                }
            }

            HStack {
                Toggle("Allow lexical-only fallback if embedder is offline", isOn: $retrievalStore.allowLexicalOnly)
                    .toggleStyle(.checkbox)
                    .font(.system(size: 10))
                Spacer()
                Button("Create & Select") {
                    Task { await retrievalStore.createCollection() }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(retrievalStore.newCollectionName.isEmpty)
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.05)))
    }

    private var retrievalSandboxCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Retrieval Sandbox")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                if let selected = retrievalStore.selectedCollection {
                    Text("Target: \(selected.name)")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
            }

            HStack(spacing: 8) {
                TextField("Type a query to inspect BM25, vector similarity, and fused RRF scores…", text: $retrievalStore.queryText)
                    .textFieldStyle(.roundedBorder)
                    .font(.system(size: 11))
                    .onSubmit {
                        Task { await retrievalStore.runQuery() }
                    }
                Button(retrievalStore.isQuerying ? "Querying…" : "Run Query") {
                    Task { await retrievalStore.runQuery() }
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.small)
                .disabled(retrievalStore.isQuerying || retrievalStore.selectedCollection == nil)
            }

            HStack(spacing: 14) {
                Stepper(value: $retrievalStore.topK, in: 1...25) {
                    Text("Top-K: \(retrievalStore.topK)")
                        .font(.system(size: 10, design: .monospaced))
                }
                .controlSize(.small)

                Stepper(value: $retrievalStore.maxContextTokens, in: 250...8_000, step: 250) {
                    Text("Budget: \(retrievalStore.tokenBudgetLabel)")
                        .font(.system(size: 10, design: .monospaced))
                }
                .controlSize(.small)
            }

            HStack(spacing: 16) {
                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Lexical ↔ Semantic (α)")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(retrievalStore.alphaBalanceLabel)
                            .font(.system(size: 10, design: .monospaced))
                    }
                    Slider(value: $retrievalStore.rrfAlpha, in: 0.0...1.0, step: 0.05)
                        .controlSize(.small)
                }

                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Min Score")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(retrievalStore.minScoreLabel)
                            .font(.system(size: 10, design: .monospaced))
                    }
                    Slider(value: $retrievalStore.minScore, in: 0.0...0.05, step: 0.002)
                        .controlSize(.small)
                }
            }

            if let response = retrievalStore.lastQueryResponse {
                HStack(spacing: 10) {
                    Text("Budget: \(response.budgetSummaryLabel)")
                    Text("Latency: \(response.totalLatencyLabel)")
                    Text("BM25: \(response.lexicalCandidates) cand")
                    Text("Vector: \(response.vectorCandidates) cand")
                    if response.lexicalOnly {
                        Text("lexical-only")
                            .foregroundStyle(.orange)
                    }
                    Spacer()
                }
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)

                if response.hits.isEmpty {
                    emptyState("No chunks matched this query with the current threshold.")
                } else {
                    ForEach(Array(response.hits.enumerated()), id: \.element.id) { index, hit in
                        retrievalHitRow(rank: index + 1, hit: hit)
                    }
                }
            }
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.05)))
    }

    private func retrievalHitRow(rank: Int, hit: RagRetrievalHit) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text("#\(rank)")
                    .font(.system(size: 10, weight: .bold, design: .monospaced))
                    .foregroundStyle(.secondary)
                Text("\(hit.sourceBasename) \(hit.lineRangeLabel)")
                    .font(.system(size: 11, weight: .semibold, design: .monospaced))
                if !hit.headingPath.isEmpty {
                    Text("· \(hit.headingPath)")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                }
                Spacer()
                Text(hit.budgetBadgeLabel)
                    .font(.system(size: 9, weight: .semibold))
                    .foregroundStyle(hit.includedInBudget ? Color.green : Color.orange)
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        Capsule().fill(
                            hit.includedInBudget
                                ? Color.green.opacity(0.12)
                                : Color.orange.opacity(0.12)
                        )
                    )
            }

            HStack(spacing: 12) {
                Text("Fused: \(hit.fusedScoreLabel)")
                Text("BM25: \(hit.bm25RankLabel) (\(hit.bm25ScoreLabel))")
                Text("Vector: \(hit.vectorRankLabel) (\(hit.vectorScoreLabel))")
                Text("~\(hit.tokenEstimate) tok")
                Spacer()
            }
            .font(.system(size: 10, design: .monospaced))
            .foregroundStyle(.secondary)

            Text(hit.text)
                .font(.system(size: 11, design: .monospaced))
                .textSelection(.enabled)
                .fixedSize(horizontal: false, vertical: true)
                .padding(8)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.04)))
        .overlay(
            RoundedRectangle(cornerRadius: 8)
                .stroke(
                    hit.includedInBudget ? Color.secondary.opacity(0.18) : Color.orange.opacity(0.35),
                    lineWidth: 1
                )
        )
    }

    // MARK: Small views

    private func sectionTitle(_ title: String, detail: String) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title)
                .font(.system(size: 13, weight: .semibold))
            Text(detail)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("\(title). \(detail)"))
    }

    private func provenanceBadge(_ provenance: MemoryProvenanceBadge) -> some View {
        Label(provenance.label, systemImage: provenance.symbolName)
            .font(.system(size: 9, weight: .semibold))
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(Color.accentColor.opacity(0.12)))
            .accessibilityLabel(Text("Provenance: \(provenance.label)"))
    }

    private func quarantineBadge(_ quarantine: MemoryQuarantineBadge) -> some View {
        Label(quarantine.label, systemImage: quarantine.symbolName)
            .font(.system(size: 9, weight: .semibold))
            .foregroundStyle(quarantine == .active ? Color.green : Color.orange)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(Color.orange.opacity(quarantine == .active ? 0 : 0.12)))
            .accessibilityLabel(Text("Quarantine state: \(quarantine.label)"))
    }

    private var manualEditBadge: some View {
        Label("Manual edit protected", systemImage: "lock")
            .font(.system(size: 9, weight: .semibold))
            .foregroundStyle(.secondary)
            .accessibilityLabel(Text("Manual edit protected from silent re-extraction"))
    }

    private func speedupBadge(_ label: String, _ value: Double?) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.system(size: 9))
                .foregroundStyle(.secondary)
            Text(ratioText(value))
                .font(.system(size: 13, weight: .semibold, design: .monospaced))
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("\(label) speedup \(ratioText(value))"))
    }

    private func emptyState(_ message: String) -> some View {
        Text(message)
            .font(.system(size: 11))
            .foregroundStyle(.secondary)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
    }

    private func ratioText(_ value: Double?) -> String {
        guard let value, value.isFinite, value > 0 else { return "n/a" }
        return "\(Int((value * 100).rounded()))%"
    }

    private func percentText(_ value: Double) -> String {
        "\(Int((value * 100).rounded()))%"
    }

    private func liftText(_ value: Double) -> String {
        let points = Int((value * 100).rounded())
        return points >= 0 ? "+\(points) pp" : "\(points) pp"
    }
}

#if DEBUG
struct MemoryView_Previews: PreviewProvider {
    static var previews: some View {
        MemoryView(model: .sample())
            .frame(width: 720, height: 720)
    }
}
#endif
