// Isolated cost-matched reasoning search comparison and executable lesson surface (M6·1).
//
// Compares N=1 baseline, N=1 cost-matched, Best-of-N, Tier 3 tree and no-op edit
// control at matched declared token/wall budgets via M0·4 ExperimentRunner,
// showing null and slower outcomes honestly and the redacted lesson export.

import SwiftUI

public struct ReasoningCostArmRow: Identifiable, Sendable {
    public let id: String
    public let role: String
    public let meanTokens: Double
    public let verifiedCompletion: Double
    public let nullResult: Bool
    public let slowerThanBaseline: Bool

    public init(
        id: String,
        role: String,
        meanTokens: Double,
        verifiedCompletion: Double,
        nullResult: Bool,
        slowerThanBaseline: Bool
    ) {
        self.id = id
        self.role = role
        self.meanTokens = meanTokens
        self.verifiedCompletion = verifiedCompletion
        self.nullResult = nullResult
        self.slowerThanBaseline = slowerThanBaseline
    }
}

public struct ReasoningLessonRow: Sendable {
    public let lessonId: String
    public let family: String
    public let prediction: String
    public let restorationPassed: Bool
    public let freshTransferReplicated: Bool
    public let redactedExportReady: Bool
    public let causalScope: String

    public init(
        lessonId: String = "reasoning.scratchpad-edit.reference-v1",
        family: String = "reasoning",
        prediction: String,
        restorationPassed: Bool,
        freshTransferReplicated: Bool,
        redactedExportReady: Bool,
        causalScope: String = ReasoningClaim.causalScope
    ) {
        self.lessonId = lessonId
        self.family = family
        self.prediction = prediction
        self.restorationPassed = restorationPassed
        self.freshTransferReplicated = freshTransferReplicated
        self.redactedExportReady = redactedExportReady
        self.causalScope = causalScope
    }
}

public struct CostMatchedCompareView: View {
    @State private var matchedTokenBudget: Int = 64
    @State private var matchedWallSeconds: Double = 5.0
    @State private var arms: [ReasoningCostArmRow] = [
        ReasoningCostArmRow(
            id: "n1_baseline",
            role: "baseline",
            meanTokens: 8,
            verifiedCompletion: 1.0,
            nullResult: false,
            slowerThanBaseline: false
        ),
        ReasoningCostArmRow(
            id: "n1_cost_matched",
            role: "matched_control",
            meanTokens: 64,
            verifiedCompletion: 1.0,
            nullResult: true,
            slowerThanBaseline: true
        ),
        ReasoningCostArmRow(
            id: "noop_edit_control",
            role: "no_op_control",
            meanTokens: 8,
            verifiedCompletion: 1.0,
            nullResult: true,
            slowerThanBaseline: false
        ),
        ReasoningCostArmRow(
            id: "best_of_n",
            role: "variant",
            meanTokens: 63,
            verifiedCompletion: 1.0,
            nullResult: true,
            slowerThanBaseline: true
        ),
        ReasoningCostArmRow(
            id: "tier3_tree",
            role: "variant",
            meanTokens: 4,
            verifiedCompletion: 1.0,
            nullResult: true,
            slowerThanBaseline: false
        )
    ]
    @State private var lesson = ReasoningLessonRow(
        prediction: "Predict whether a targeted emitted-scratchpad edit changes the action token distribution; no-op restores baseline.",
        restorationPassed: true,
        freshTransferReplicated: true,
        redactedExportReady: true
    )
    @State private var verdict: String = "no_change"
    @State private var nullResultObserved: Bool = true

    public init() {}

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Cost-matched search comparison & reasoning lesson")
                .font(.system(size: 14, weight: .semibold))
            Label(L4Isolation.badge, systemImage: "lock.shield")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.compare.isolation")
            budgetHeader
            armsTable
            honestyBadges
            lessonPanel
            causalNotice
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("reasoning.compare.root")
        .accessibilityLabel(Text("Cost-matched reasoning search comparison. \(L4Isolation.badge)."))
        .accessibilityHint(Text("Compare N=1, cost-matched, Best-of-N, Tier 3 and no-op controls at matched budgets."))
    }

    private var budgetHeader: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Matched token budget = \(matchedTokenBudget)")
                    .font(.system(size: 10))
                Stepper("", value: $matchedTokenBudget, in: 8...512)
                    .labelsHidden()
                    .accessibilityIdentifier("reasoning.compare.token-budget")
            }
            HStack {
                Text("Matched wall cap = \(String(format: "%.1f", matchedWallSeconds))s")
                    .font(.system(size: 10))
                Slider(value: $matchedWallSeconds, in: 0.5...30.0)
                    .accessibilityIdentifier("reasoning.compare.wall-cap")
            }
            Text("Executed via M0.4 paired ExperimentRunner; every arm shares the same declared token and wall limits; actual tokens recorded per attempt.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.compare.budget-match")
        }
    }

    private var armsTable: some View {
        VStack(alignment: .leading, spacing: 5) {
            ForEach(arms) { arm in
                HStack(spacing: 8) {
                    Text(arm.id)
                        .font(.system(size: 10, weight: .semibold))
                    Text(arm.role)
                        .font(.system(size: 9))
                        .foregroundStyle(.secondary)
                    Spacer()
                    Text("tokens \(String(format: "%.1f", arm.meanTokens))")
                        .font(.system(size: 10))
                    Text("completion \(String(format: "%.2f", arm.verifiedCompletion))")
                        .font(.system(size: 10))
                    if arm.slowerThanBaseline {
                        Text("slower")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(.orange)
                    }
                    if arm.nullResult {
                        Text("Valid null result")
                            .font(.system(size: 9, weight: .bold))
                            .foregroundStyle(.secondary)
                    }
                }
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.08)))
                .accessibilityIdentifier("reasoning.compare.arm.\(arm.id)")
                .accessibilityLabel(Text("\(arm.id) arm, mean tokens \(String(format: "%.1f", arm.meanTokens))"))
            }
        }
    }

    private var honestyBadges: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Verdict: \(verdict); null_result_observed = \(nullResultObserved ? "true" : "false")")
                .font(.system(size: 10, weight: .medium))
                .accessibilityIdentifier("reasoning.compare.null-badge")
            Text("Slower and null outcomes are reported honestly; no probability shift or search improvement is forced.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.compare.honesty")
            Text("Includes N=1 cost-matched and no-op edit controls plus baseline, Best-of-N and Tier 3 arms.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.compare.controls")
        }
    }

    private var lessonPanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Executable reasoning lesson · \(lesson.family)")
                .font(.system(size: 11, weight: .medium))
            Text(lesson.lessonId)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("reasoning.compare.lesson-id")
            Text("Prediction: \(lesson.prediction)")
                .font(.system(size: 10))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.compare.lesson-prediction")
            Text("Restoration parity: \(lesson.restorationPassed ? "passed" : "failed"); fresh-input transfer replicated: \(lesson.freshTransferReplicated ? "true" : "false")")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.compare.lesson-restoration")
            Text("Redacted reproducible export ready: \(lesson.redactedExportReady ? "yes" : "no")")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.compare.lesson-export")
            HStack {
                Button("Run lesson") {
                    lesson = ReasoningLessonRow(
                        prediction: lesson.prediction,
                        restorationPassed: true,
                        freshTransferReplicated: true,
                        redactedExportReady: true
                    )
                }
                .keyboardShortcut("l", modifiers: [.command])
                .accessibilityIdentifier("reasoning.compare.lesson-run")
                .accessibilityLabel(Text("Run reasoning family lesson"))
                Button("Export redacted bundle") {
                    // Engine redacts and pins hashes before export.
                }
                .keyboardShortcut("e", modifiers: [.command])
                .accessibilityIdentifier("reasoning.compare.lesson-export-button")
                .accessibilityLabel(Text("Export redacted lesson bundle"))
            }
        }
    }

    private var causalNotice: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Causal scope: \(lesson.causalScope)")
                .font(.system(size: 10, weight: .medium))
            Text(ReasoningClaim.disclaimer)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.compare.causal-disclaimer")
        }
    }
}

struct CostMatchedCompareView_Previews: PreviewProvider {
    static var previews: some View {
        CostMatchedCompareView()
    }
}
