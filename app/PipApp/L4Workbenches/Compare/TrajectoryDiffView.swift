// Subgoal/step trajectory alignment and honest outcome display (M5·4).
//
// Shows denominators (n_completed / n_total), uncertainty (CI / spread), cost
// (tokens/latency/steps), and every timeout, error, inconclusive or null result
// without hiding non-success outcomes.

import SwiftUI

public enum CompareAlignmentMode: String, CaseIterable, Identifiable, Sendable {
    case step
    case subgoal

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .step: return "By step"
        case .subgoal: return "By subgoal"
        }
    }

    public var note: String {
        switch self {
        case .step:
            return "Aligned by step index; divergent paths remain marked."
        case .subgoal:
            return "Aligned by subgoal; step numbers are never paired for divergent paths."
        }
    }
}

public struct CompareArmOutcomeRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let role: String
    public let nCompleted: Int
    public let nTotal: Int
    public let ciText: String
    public let spreadText: String
    public let steps: Int
    public let tokens: Int
    public let elapsedMilliseconds: Int
    public let timeoutCount: Int
    public let errorCount: Int
    public let inconclusiveCount: Int
    public let nullCount: Int
    public let falseCompletions: Int

    public var denominatorLabel: String { "\(nCompleted) / \(nTotal)" }

    public init(
        id: String,
        role: String,
        nCompleted: Int,
        nTotal: Int,
        ciText: String,
        spreadText: String,
        steps: Int,
        tokens: Int,
        elapsedMilliseconds: Int,
        timeoutCount: Int,
        errorCount: Int,
        inconclusiveCount: Int,
        nullCount: Int,
        falseCompletions: Int
    ) {
        self.id = id
        self.role = role
        self.nCompleted = nCompleted
        self.nTotal = nTotal
        self.ciText = ciText
        self.spreadText = spreadText
        self.steps = steps
        self.tokens = tokens
        self.elapsedMilliseconds = elapsedMilliseconds
        self.timeoutCount = timeoutCount
        self.errorCount = errorCount
        self.inconclusiveCount = inconclusiveCount
        self.nullCount = nullCount
        self.falseCompletions = falseCompletions
    }
}

public struct ComparePreservedIssueRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let armID: String
    public let kind: String
    public let status: String
    public let detail: String
    public let failureDetail: String?

    public init(
        id: String,
        armID: String,
        kind: String,
        status: String,
        detail: String,
        failureDetail: String? = nil
    ) {
        self.id = id
        self.armID = armID
        self.kind = kind
        self.status = status
        self.detail = detail
        self.failureDetail = failureDetail
    }
}

public struct CompareAlignedCell: Identifiable, Equatable, Sendable {
    public var id: String { armID }
    public let armID: String
    public let present: Bool
    public let actions: [String]
    public let stepIDs: [String]

    public init(armID: String, present: Bool, actions: [String], stepIDs: [String]) {
        self.armID = armID
        self.present = present
        self.actions = actions
        self.stepIDs = stepIDs
    }
}

public struct CompareAlignedGroupRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let alignmentKey: String
    public let cells: [CompareAlignedCell]
    public let divergent: Bool
    public let missingArmIDs: [String]

    public init(
        id: String,
        alignmentKey: String,
        cells: [CompareAlignedCell],
        divergent: Bool,
        missingArmIDs: [String]
    ) {
        self.id = id
        self.alignmentKey = alignmentKey
        self.cells = cells
        self.divergent = divergent
        self.missingArmIDs = missingArmIDs
    }
}

public final class CompareTrajectoryModel: ObservableObject {
    @Published public var outcomes: [CompareArmOutcomeRow]
    @Published public var issues: [ComparePreservedIssueRow]
    @Published public var groups: [CompareAlignedGroupRow]
    @Published public var divergent: Bool
    @Published public var trialID: String
    @Published public var armIDs: [String]

    public init(
        outcomes: [CompareArmOutcomeRow],
        issues: [ComparePreservedIssueRow],
        groups: [CompareAlignedGroupRow],
        divergent: Bool,
        trialID: String,
        armIDs: [String]
    ) {
        self.outcomes = outcomes
        self.issues = issues
        self.groups = groups
        self.divergent = divergent
        self.trialID = trialID
        self.armIDs = armIDs
    }

    public static func sample() -> CompareTrajectoryModel {
        let outcomes = [
            CompareArmOutcomeRow(
                id: "baseline",
                role: "baseline",
                nCompleted: 5,
                nTotal: 5,
                ciText: "t CI [0.0000, 0.0000]; bootstrap [0.0000, 0.0000]",
                spreadText: "sd 0.0000 · se 0.0000",
                steps: 6,
                tokens: 12,
                elapsedMilliseconds: 3600,
                timeoutCount: 0,
                errorCount: 0,
                inconclusiveCount: 0,
                nullCount: 0,
                falseCompletions: 0
            ),
            CompareArmOutcomeRow(
                id: "intervention",
                role: "variant",
                nCompleted: 0,
                nTotal: 5,
                ciText: "t CI [-1.0000, -1.0000]; bootstrap [-1.0000, -1.0000]",
                spreadText: "sd 0.0000 · se 0.0000",
                steps: 0,
                tokens: 0,
                elapsedMilliseconds: 0,
                timeoutCount: 1,
                errorCount: 2,
                inconclusiveCount: 1,
                nullCount: 1,
                falseCompletions: 0
            ),
            CompareArmOutcomeRow(
                id: "matched_control",
                role: "matched_control",
                nCompleted: 5,
                nTotal: 5,
                ciText: "t CI [0.0000, 0.0000]; bootstrap [0.0000, 0.0000]",
                spreadText: "sd 0.0000 · se 0.0000",
                steps: 6,
                tokens: 12,
                elapsedMilliseconds: 3600,
                timeoutCount: 0,
                errorCount: 0,
                inconclusiveCount: 0,
                nullCount: 0,
                falseCompletions: 0
            )
        ]
        let issues = [
            ComparePreservedIssueRow(
                id: "issue-timeout",
                armID: "intervention",
                kind: "timeout",
                status: "timeout",
                detail: "Step budget exhausted before decision",
                failureDetail: "AdapterTimeout: step budget exhausted"
            ),
            ComparePreservedIssueRow(
                id: "issue-inconclusive",
                armID: "intervention",
                kind: "inconclusive",
                status: "inconclusive",
                detail: "No actionable proposal returned"
            ),
            ComparePreservedIssueRow(
                id: "issue-null",
                armID: "intervention",
                kind: "no_change",
                status: "no_change",
                detail: "Deliberately no-effect arm; null result is valid"
            ),
            ComparePreservedIssueRow(
                id: "issue-parse",
                armID: "intervention",
                kind: "parse_error",
                status: "parse_error",
                detail: "Raw predictor output was not structured JSON"
            )
        ]
        let groups = [
            CompareAlignedGroupRow(
                id: "subgoal:open-file",
                alignmentKey: "subgoal:open-file",
                cells: [
                    CompareAlignedCell(
                        armID: "baseline",
                        present: true,
                        actions: ["click folder", "click file", "click Open", "wait", "click Open file", "finish"],
                        stepIDs: ["p1", "p2", "p3", "p4", "p5", "p6"]
                    ),
                    CompareAlignedCell(
                        armID: "intervention",
                        present: true,
                        actions: ["wait"],
                        stepIDs: ["p1"]
                    ),
                    CompareAlignedCell(
                        armID: "matched_control",
                        present: true,
                        actions: ["click folder", "click file", "click Open", "wait", "click Open file", "finish"],
                        stepIDs: ["p1", "p2", "p3", "p4", "p5", "p6"]
                    )
                ],
                divergent: true,
                missingArmIDs: []
            )
        ]
        return CompareTrajectoryModel(
            outcomes: outcomes,
            issues: issues,
            groups: groups,
            divergent: true,
            trialID: "trial-0123456789abcdef",
            armIDs: ["baseline", "intervention", "matched_control"]
        )
    }
}

public struct TrajectoryDiffView: View {
    @Environment(\.pipComparePromotionStore) private var liveStore
    @ObservedObject private var model: CompareTrajectoryModel
    @State private var alignmentMode: CompareAlignmentMode = .subgoal

    public init(model: CompareTrajectoryModel = .sample()) {
        self.model = model
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let liveStore {
                    PipCompareLiveDiffPanel(store: liveStore)
                }
                header
                alignmentPicker
                outcomeTable
                issuesSection
                alignmentSection
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.trajectory.root")
        .accessibilityLabel(
            Text("Isolated predict-only trajectory diff. \(L4Isolation.badge). Denominators, uncertainty, cost and every timeout or inconclusive result are shown.")
        )
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("2 · Trajectory alignment & outcomes")
                .font(.system(size: 13, weight: .semibold))
            Text("Trial \(model.trialID) · arms: \(model.armIDs.joined(separator: ", "))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var alignmentPicker: some View {
        VStack(alignment: .leading, spacing: 4) {
            Picker("Alignment mode", selection: $alignmentMode) {
                ForEach(CompareAlignmentMode.allCases) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.segmented)
            .accessibilityIdentifier("compare.trajectory.alignment-picker")
            .accessibilityLabel(Text("Align trajectories by step or subgoal"))
            Text(alignmentMode.note)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.trajectory.alignment-note")
        }
    }

    private var outcomeTable: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Arm outcomes: denominator, uncertainty, cost, non-success counts")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.outcomes) { row in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 8) {
                        Text(row.id)
                            .font(.system(size: 11, weight: .semibold))
                        Text(row.role)
                            .font(.system(size: 9))
                            .foregroundStyle(.secondary)
                        Text("completed \(row.denominatorLabel)")
                            .font(.system(size: 10, design: .monospaced))
                            .accessibilityIdentifier("compare.trajectory.denominator.\(row.id)")
                        Spacer()
                    }
                    Text("Uncertainty: \(row.ciText) · spread: \(row.spreadText)")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                    Text("Cost: \(row.steps) steps · \(row.tokens) tokens · \(row.elapsedMilliseconds) ms")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                    HStack(spacing: 6) {
                        if row.timeoutCount > 0 {
                            compareBadge("timeout \(row.timeoutCount)", symbol: "clock.badge.exclamationmark", tint: .orange)
                        }
                        if row.errorCount > 0 {
                            compareBadge("error \(row.errorCount)", symbol: "xmark.octagon", tint: .red)
                        }
                        if row.inconclusiveCount > 0 {
                            compareBadge("inconclusive \(row.inconclusiveCount)", symbol: "questionmark.diamond", tint: .orange)
                        }
                        if row.nullCount > 0 {
                            compareBadge("valid null \(row.nullCount)", symbol: "equal.circle", tint: .secondary)
                        }
                        if row.falseCompletions > 0 {
                            compareBadge("false completion \(row.falseCompletions)", symbol: "exclamationmark.octagon", tint: .red)
                        }
                        Spacer()
                    }
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("compare.trajectory.arm.\(row.id)")
                .accessibilityLabel(
                    Text("\(row.id) \(row.role): completed \(row.denominatorLabel), \(row.ciText), spread \(row.spreadText), cost \(row.steps) steps \(row.tokens) tokens \(row.elapsedMilliseconds) milliseconds, timeouts \(row.timeoutCount), errors \(row.errorCount), inconclusive \(row.inconclusiveCount), null \(row.nullCount)")
                )
            }
        }
    }

    private var issuesSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Preserved timeouts, errors, inconclusive and null results (\(model.issues.count))")
                .font(.system(size: 11, weight: .semibold))
            if model.issues.isEmpty {
                Text("No timeout, error or inconclusive attempt was recorded.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            } else {
                ForEach(model.issues) { issue in
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        Text(issue.kind)
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(issue.kind == "no_change" ? Color.secondary : Color.orange)
                        Text("\(issue.armID) · \(issue.status) · \(issue.detail)")
                            .font(.system(size: 10))
                            .fixedSize(horizontal: false, vertical: true)
                        Spacer()
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("compare.trajectory.issue.\(issue.id)")
                    .accessibilityLabel(
                        Text("\(issue.kind) on \(issue.armID), status \(issue.status): \(issue.detail)")
                    )
                }
            }
        }
        .accessibilityIdentifier("compare.trajectory.issues")
    }

    private var alignmentSection: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text("Aligned trajectories (\(alignmentMode.title.lowercased()))")
                    .font(.system(size: 11, weight: .semibold))
                if model.divergent {
                    compareBadge("divergent paths", symbol: "arrow.triangle.branch", tint: .orange)
                }
                Spacer()
            }
            if model.groups.isEmpty {
                Text("No aligned trajectory groups loaded.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            } else {
                ForEach(model.groups) { group in
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(spacing: 6) {
                            Text(group.alignmentKey)
                                .font(.system(size: 11, weight: .semibold))
                            if group.divergent {
                                compareBadge("divergent", symbol: "arrow.triangle.branch", tint: .orange)
                            }
                            if !group.missingArmIDs.isEmpty {
                                Text("missing: \(group.missingArmIDs.joined(separator: ", "))")
                                    .font(.system(size: 10))
                                    .foregroundStyle(.orange)
                            }
                            Spacer()
                        }
                        ForEach(group.cells) { cell in
                            HStack(alignment: .firstTextBaseline, spacing: 6) {
                                Text(cell.armID)
                                    .font(.system(size: 10, design: .monospaced))
                                    .frame(width: 110, alignment: .leading)
                                Text(cell.present ? (cell.actions.isEmpty ? "no steps" : cell.actions.joined(separator: " → ")) : "missing step")
                                    .font(.system(size: 10))
                                    .foregroundStyle(cell.present ? Color.primary : Color.orange)
                                Spacer()
                            }
                            .accessibilityElement(children: .combine)
                            .accessibilityLabel(
                                Text("Arm \(cell.armID) at \(group.alignmentKey): \(cell.present ? cell.actions.joined(separator: ", ") : "missing")")
                            )
                        }
                    }
                    .padding(8)
                    .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
                    .accessibilityElement(children: .contain)
                    .accessibilityIdentifier("compare.trajectory.group.\(group.id)")
                }
            }
            Text("Step-number pairing used: \(alignmentMode == .step ? "yes" : "no")")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.trajectory.step-pairing-flag")
        }
    }

    private func compareBadge(_ label: String, symbol: String, tint: Color) -> some View {
        Label(label, systemImage: symbol)
            .font(.system(size: 9, weight: .semibold))
            .foregroundStyle(tint)
            .padding(.horizontal, 6)
            .padding(.vertical, 2)
            .background(Capsule().fill(tint.opacity(0.12)))
            .accessibilityLabel(Text(label))
    }
}

struct CompareTrajectoryDiffView_Previews: PreviewProvider {
    static var previews: some View {
        TrajectoryDiffView()
    }
}
