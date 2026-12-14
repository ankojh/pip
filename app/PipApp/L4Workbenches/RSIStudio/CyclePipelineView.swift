// Five-stage Tier A RSI cycle pipeline view (M9·1).
//
// Mirrors `RsiStage` and `RsiCycleOutcome` in `pip_workbenches.rsi.controller`.
// Surfaces accepted, rejected, timeout, no_change and inconclusive as normal
// first-class system outcomes, editable future-run config versioning, immutable
// baseline/rollback record, and the M9·2 Tier B/C + promotion + watchdog boundary.

import SwiftUI

public enum RSICycleStage: String, CaseIterable, Identifiable, Sendable {
    case harvestDiagnose = "harvest_diagnose"
    case proposeMutation = "propose_mutation"
    case isolateEvaluate = "isolate_evaluate"
    case selectGate = "select_gate"
    case promoteHandoffRollback = "promote_handoff_rollback"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .harvestDiagnose: return "Harvest & Diagnose"
        case .proposeMutation: return "Propose Mutation"
        case .isolateEvaluate: return "Isolate & Evaluate"
        case .selectGate: return "Select & Gate"
        case .promoteHandoffRollback: return "Promote Handoff / Rollback"
        }
    }

    public var symbolName: String {
        switch self {
        case .harvestDiagnose: return "tray.and.arrow.down"
        case .proposeMutation: return "wand.and.stars"
        case .isolateEvaluate: return "gearshape.2"
        case .selectGate: return "checkmark.seal"
        case .promoteHandoffRollback: return "arrow.uturn.backward.circle"
        }
    }

    public var editableSurfaceScope: String {
        switch self {
        case .harvestDiagnose:
            return "Diagnoser model/prompt, error taxonomy; dev_failure_pool only"
        case .proposeMutation:
            return "Tier A prompts/context/procedures/hyperparameters within bounds"
        case .isolateEvaluate:
            return "Paired sandbox_validation only; baseline copy immutable; zero desktop input"
        case .selectGate:
            return "Five ordered gates; immutable floors; hidden frozen_release at Gate 4"
        case .promoteHandoffRollback:
            return "M9·1 emits handoff/rollback record; atomic swap & live watchdog are M9·2"
        }
    }

    public var isM92OwnedExecution: Bool {
        self == .promoteHandoffRollback
    }

    public var accessibilityIdentifier: String {
        "rsi.pipeline.stage.\(rawValue)"
    }
}

public enum RSICycleOutcomeKind: String, CaseIterable, Sendable {
    case accepted
    case rejected
    case timeout
    case noChange = "no_change"
    case inconclusive

    public var label: String {
        switch self {
        case .accepted: return "Accepted"
        case .rejected: return "Rejected"
        case .timeout: return "Timeout"
        case .noChange: return "No change"
        case .inconclusive: return "Inconclusive"
        }
    }

    public var isNormalOutcome: Bool { true }

    public var symbolName: String {
        switch self {
        case .accepted: return "checkmark.circle"
        case .rejected: return "xmark.circle"
        case .timeout: return "clock.badge.exclamationmark"
        case .noChange: return "equal.circle"
        case .inconclusive: return "questionmark.circle"
        }
    }
}

public struct RSICycleStageSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let stage: RSICycleStage
    public let statusLabel: String
    public let detail: String
    public let isActive: Bool

    public init(stage: RSICycleStage, statusLabel: String, detail: String, isActive: Bool = false) {
        self.id = stage.rawValue
        self.stage = stage
        self.statusLabel = statusLabel
        self.detail = detail
        self.isActive = isActive
    }
}

public struct RSICyclePipelineSnapshot: Equatable, Sendable {
    public let cycleID: String
    public let cycleIndex: Int
    public let configVersion: Int
    public let configSHA256: String
    public let policyVersion: Int
    public let policySHA256: String
    public let outcome: RSICycleOutcomeKind
    public let reason: String
    public let stages: [RSICycleStageSnapshot]
    public let editableConfigSummary: [String]
    public let rollbackTargetCandidateID: String
    public let baselineStateImmutable: Bool
    public let handoffRecordPresent: Bool
    public let pointerSwapPerformed: Bool
    public let liveWatchdogAttached: Bool

    public init(
        cycleID: String,
        cycleIndex: Int,
        configVersion: Int,
        configSHA256: String,
        policyVersion: Int,
        policySHA256: String,
        outcome: RSICycleOutcomeKind,
        reason: String,
        stages: [RSICycleStageSnapshot],
        editableConfigSummary: [String],
        rollbackTargetCandidateID: String,
        baselineStateImmutable: Bool = true,
        handoffRecordPresent: Bool = false,
        pointerSwapPerformed: Bool = false,
        liveWatchdogAttached: Bool = false
    ) {
        self.cycleID = cycleID
        self.cycleIndex = cycleIndex
        self.configVersion = configVersion
        self.configSHA256 = configSHA256
        self.policyVersion = policyVersion
        self.policySHA256 = policySHA256
        self.outcome = outcome
        self.reason = reason
        self.stages = stages
        self.editableConfigSummary = editableConfigSummary
        self.rollbackTargetCandidateID = rollbackTargetCandidateID
        self.baselineStateImmutable = baselineStateImmutable
        self.handoffRecordPresent = handoffRecordPresent
        self.pointerSwapPerformed = pointerSwapPerformed
        self.liveWatchdogAttached = liveWatchdogAttached
    }

    public static func sample() -> RSICyclePipelineSnapshot {
        RSICyclePipelineSnapshot(
            cycleID: "cycle-4d2f8a1b0c9e7d6f",
            cycleIndex: 1,
            configVersion: 1,
            configSHA256: "1111111111111111111111111111111111111111111111111111111111111111",
            policyVersion: 1,
            policySHA256: "2222222222222222222222222222222222222222222222222222222222222222",
            outcome: .rejected,
            reason: "below_min_meaningful_effect at Gate 4; rollback target baseline retained",
            stages: [
                RSICycleStageSnapshot(
                    stage: .harvestDiagnose,
                    statusLabel: "completed",
                    detail: "Diagnosed dev_failure_pool cluster grounding_miss; frozen release invisible"
                ),
                RSICycleStageSnapshot(
                    stage: .proposeMutation,
                    statusLabel: "completed",
                    detail: "Tier A prompt patch proposed within editable bounds"
                ),
                RSICycleStageSnapshot(
                    stage: .isolateEvaluate,
                    statusLabel: "completed",
                    detail: "Paired M0·4 sandbox validation improved; independent evaluator authority"
                ),
                RSICycleStageSnapshot(
                    stage: .selectGate,
                    statusLabel: "rejected at Gate 4",
                    detail: "Hidden release aggregate below minimum meaningful effect; no case-level feedback leaked"
                ),
                RSICycleStageSnapshot(
                    stage: .promoteHandoffRollback,
                    statusLabel: "rollback record",
                    detail: "Active profile pointer untouched; M9·2 owns promotion and watchdog"
                ),
            ],
            editableConfigSummary: [
                "diagnoser model/prompt · error taxonomy · mutator strategy/temperature",
                "budgets (cycles/candidates/wall clock/tokens) · stopping criteria · editable fitness weights",
                "active cycle config snapshot v1 remains frozen when future edits create v2",
            ],
            rollbackTargetCandidateID: "baseline",
            baselineStateImmutable: true,
            handoffRecordPresent: false,
            pointerSwapPerformed: false,
            liveWatchdogAttached: false
        )
    }
}

public struct CyclePipelineView: View {
    public let snapshot: RSICyclePipelineSnapshot

    public init(snapshot: RSICyclePipelineSnapshot = .sample()) {
        self.snapshot = snapshot
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                outcomeRow
                stageList
                editableConfigPanel
                handoffAndRollbackPanel
                RSIWorkbenchBoundaryNotice(
                    message: "Tier A executable in M9·1. Tier B/C execution, population/crossover search execution, atomic pointer swap and live watchdog are M9·2-owned; pointer swap performed=false, live watchdog attached=false.",
                    identifier: "rsi.pipeline.m9-2-boundary"
                )
            }
            .padding(10)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.pipeline.root")
        .accessibilityLabel(
            Text("Isolated predict-only five-stage RSI cycle pipeline. \(L4Isolation.badge). Harvest and Diagnose, Propose Mutation, Isolate and Evaluate, Select and Gate, Promote Handoff and Rollback.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Five-stage Tier A RSI cycle")
                .font(.system(size: 13, weight: .semibold))
            Text(snapshot.cycleID)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Spacer()
            Text("config v\(snapshot.configVersion) · policy v\(snapshot.policyVersion)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("rsi.pipeline.config-policy-version")
        }
    }

    private var outcomeRow: some View {
        HStack(spacing: 10) {
            Label(
                "Outcome: \(snapshot.outcome.label)",
                systemImage: snapshot.outcome.symbolName
            )
            .font(.system(size: 12, weight: .semibold))
            .accessibilityIdentifier("rsi.pipeline.outcome")
            .accessibilityLabel(Text("Cycle outcome \(snapshot.outcome.label), a first-class normal system outcome."))
            Text(snapshot.reason)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Spacer()
        }
    }

    private var stageList: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(Array(snapshot.stages.enumerated()), id: \.element.id) { index, item in
                HStack(alignment: .top, spacing: 8) {
                    Text("\(index + 1)")
                        .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        .frame(width: 18, height: 18)
                        .background(Circle().fill(Color.accentColor.opacity(0.16)))
                    Image(systemName: item.stage.symbolName)
                        .accessibilityHidden(true)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack(spacing: 6) {
                            Text(item.stage.title)
                                .font(.system(size: 12, weight: .semibold))
                            Text(item.statusLabel)
                                .font(.system(size: 10, weight: .medium))
                                .foregroundStyle(.secondary)
                            if item.stage.isM92OwnedExecution {
                                Text("M9·2 owned")
                                    .font(.system(size: 9, weight: .semibold))
                                    .padding(.horizontal, 6)
                                    .padding(.vertical, 1)
                                    .background(Capsule().fill(Color.orange.opacity(0.16)))
                            }
                        }
                        Text(item.detail)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .fixedSize(horizontal: false, vertical: true)
                        Text(item.stage.editableSurfaceScope)
                            .font(.system(size: 9))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier(item.stage.accessibilityIdentifier)
                .accessibilityLabel(Text("Stage \(index + 1), \(item.stage.title), status \(item.statusLabel). \(item.detail)"))
            }
        }
    }

    private var editableConfigPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Editable future-run settings · frozen active snapshot")
                .font(.system(size: 11, weight: .semibold))
            ForEach(snapshot.editableConfigSummary, id: \.self) { line in
                Text("• \(line)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            Text("config hash \(RSIStudioDisplay.prefix(snapshot.configSHA256)) · immutable policy hash \(RSIStudioDisplay.prefix(snapshot.policySHA256))")
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.pipeline.editable-config")
        .accessibilityLabel(Text("Editable future-run settings create a new config version; the active cycle remains frozen on its captured snapshot."))
    }

    private var handoffAndRollbackPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Label(
                snapshot.handoffRecordPresent
                    ? "Promotion handoff record emitted (M9·2 executes)"
                    : "Rollback record only · baseline pointer untouched",
                systemImage: "arrow.uturn.backward.circle"
            )
            .font(.system(size: 11, weight: .semibold))
            .accessibilityIdentifier("rsi.pipeline.handoff-rollback")
            Text("Rollback target: \(snapshot.rollbackTargetCandidateID) · baseline immutable=\(snapshot.baselineStateImmutable ? "true" : "false") · pointer swap performed=\(snapshot.pointerSwapPerformed ? "true" : "false") · live watchdog attached=\(snapshot.liveWatchdogAttached ? "true" : "false")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.pipeline.rollback")
        .accessibilityLabel(Text("Rollback record targets baseline; active profile pointer remains untouched in M9·1."))
    }
}
