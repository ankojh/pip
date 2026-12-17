// GRPO rollout group view (M8·3, L4 Training Lab, synthetic actions only).
//
// Self-contained SwiftUI: shows every rollout attempt in a group (completed,
// failed, timed-out and empty), group-relative advantages, masks and costs laid
// out on the pinned (group, seq) axes without ever dropping attempts.

import SwiftUI

public struct GRPORolloutSampleSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let status: String
    public let completionText: String
    public let reward: Double
    public let rewardUnits: String
    public let tokenCount: Int
    public let oldLogprobSum: Double
    public let tokenMask: [Bool]
    public let verifierPassed: Bool
    public let verifierDetail: String
    public let failureDetail: String
    public let failureFloorApplied: Bool

    public init(
        id: String,
        status: String = "completed",
        completionText: String = "",
        reward: Double = 0.0,
        rewardUnits: String = "reward_units",
        tokenCount: Int = 0,
        oldLogprobSum: Double = 0.0,
        tokenMask: [Bool] = [],
        verifierPassed: Bool = false,
        verifierDetail: String = "",
        failureDetail: String = "",
        failureFloorApplied: Bool = false
    ) {
        self.id = id
        self.status = status
        self.completionText = completionText
        self.reward = reward
        self.rewardUnits = rewardUnits
        self.tokenCount = tokenCount
        self.oldLogprobSum = oldLogprobSum
        self.tokenMask = tokenMask
        self.verifierPassed = verifierPassed
        self.verifierDetail = verifierDetail
        self.failureDetail = failureDetail
        self.failureFloorApplied = failureFloorApplied
    }

    public var statusLabel: String {
        switch status {
        case "completed": return "Completed"
        case "failed": return "Failed (preserved)"
        case "timeout": return "Timeout (preserved)"
        case "empty": return "Empty (preserved)"
        default: return status
        }
    }

    public var maskSummary: String {
        guard !tokenMask.isEmpty else { return "mask empty (no trainable tokens)" }
        let active = tokenMask.filter { $0 }.count
        return "\(active)/\(tokenMask.count) mask=1"
    }
}

public struct GRPORolloutGroupSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let promptID: String
    public let samples: [GRPORolloutSampleSnapshot]
    public let advantages: [Double]
    public let groupMean: Double
    public let groupStd: Double
    public let degenerate: Bool
    public let degenerateReason: String?
    public let degeneratePolicy: String
    public let updateSkipped: Bool
    public let totalAttempted: Int
    public let completedCount: Int
    public let failedCount: Int
    public let timeoutCount: Int
    public let emptyCount: Int
    public let rolloutTokensUsed: Int
    public let clipEpsilon: Double
    public let klEstimator: String
    public let klAbsentReason: String
    public let sequenceAxes: [String]
    public let maskAxes: [String]
    public let rewardUnits: String
    public let logprobUnits: String

    public init(
        id: String = "grpo-group",
        promptID: String = "prompt",
        samples: [GRPORolloutSampleSnapshot] = [],
        advantages: [Double] = [],
        groupMean: Double = 0.0,
        groupStd: Double = 0.0,
        degenerate: Bool = false,
        degenerateReason: String? = nil,
        degeneratePolicy: String = "skip_update",
        updateSkipped: Bool = false,
        totalAttempted: Int? = nil,
        completedCount: Int = 0,
        failedCount: Int = 0,
        timeoutCount: Int = 0,
        emptyCount: Int = 0,
        rolloutTokensUsed: Int = 0,
        clipEpsilon: Double = 0.2,
        klEstimator: String = "schulman_k3_nats",
        klAbsentReason: String = "kl_coef=0: frozen-release reference KL penalty absent",
        sequenceAxes: [String] = ["group", "seq"],
        maskAxes: [String] = ["group", "sequence"],
        rewardUnits: String = "reward_units",
        logprobUnits: String = "nats"
    ) {
        self.id = id
        self.promptID = promptID
        self.samples = samples
        self.advantages = advantages
        self.groupMean = groupMean
        self.groupStd = groupStd
        self.degenerate = degenerate
        self.degenerateReason = degenerateReason
        self.degeneratePolicy = degeneratePolicy
        self.updateSkipped = updateSkipped
        self.totalAttempted = totalAttempted ?? samples.count
        self.completedCount = completedCount
        self.failedCount = failedCount
        self.timeoutCount = timeoutCount
        self.emptyCount = emptyCount
        self.rolloutTokensUsed = rolloutTokensUsed
        self.clipEpsilon = clipEpsilon
        self.klEstimator = klEstimator
        self.klAbsentReason = klAbsentReason
        self.sequenceAxes = sequenceAxes
        self.maskAxes = maskAxes
        self.rewardUnits = rewardUnits
        self.logprobUnits = logprobUnits
    }

    public var denominatorLabel: String {
        "completed=\(completedCount) failed=\(failedCount) timeout=\(timeoutCount) empty=\(emptyCount) / attempted=\(totalAttempted)"
    }

    public var advantageSummary: String {
        let values = advantages.map { GRPODisplay.decimal($0, places: 4) }.joined(separator: ", ")
        return "A_i=[\(values)] · mean=\(GRPODisplay.decimal(groupMean, places: 4)) \(rewardUnits) · std=\(GRPODisplay.decimal(groupStd, places: 4)) \(rewardUnits)"
    }
}

public struct GRPORolloutGroupView: View {
    public let group: GRPORolloutGroupSnapshot
    public let liveMetric: GRPOMetricPoint?

    public init(
        group: GRPORolloutGroupSnapshot = GRPORolloutGroupSnapshot(),
        liveMetric: GRPOMetricPoint? = nil
    ) {
        self.group = group
        self.liveMetric = liveMetric
    }

    public var body: some View {
        if let liveMetric {
            liveBody(liveMetric)
        } else {
            sampleBody
        }
    }

    private func liveBody(_ metric: GRPOMetricPoint) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Step \(metric.step) · reward \(GRPODisplay.decimal(metric.meanReward)) · pass \(GRPODisplay.decimal(metric.passRate))")
                .font(.system(size: 11, weight: .semibold))
            if metric.updateSkipped {
                Text("Update skipped: no usable advantage.")
                    .font(.system(size: 10)).foregroundStyle(.secondary)
            }
            ForEach(Array(metric.rollouts.enumerated()), id: \.offset) { index, row in
                VStack(alignment: .leading, spacing: 2) {
                    Text("Attempt \(index + 1) · \(row.status ?? "status not reported") · reward \(GRPODisplay.decimal(row.reward)) · advantage \(GRPODisplay.decimal(row.advantage)) · \(row.verifierPassed ? "passed" : "not passed")")
                        .font(.system(size: 10, weight: .medium))
                    Text(row.text.isEmpty ? "Empty completion" : row.text)
                        .font(.system(size: 10, design: .monospaced)).textSelection(.enabled)
                    Text(row.verifierReason).font(.system(size: 10)).foregroundStyle(.secondary)
                }
            }
        }
        .accessibilityIdentifier("training.grpo.group.live")
    }

    private var sampleBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("Rollout group \(group.id)")
                    .font(.system(size: 13, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                    .accessibilityLabel(Text(L4Isolation.badge))
                Spacer()
                Text(group.updateSkipped ? "Update skipped" : "Update applied")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(group.updateSkipped ? Color.secondary : Color.accentColor)
                    .accessibilityIdentifier("training.grpo.rollout-group.update-status")
            }
            Text("prompt=\(group.promptID) · sequence axes=(\(group.sequenceAxes.joined(separator: ", "))) · mask axes=(\(group.maskAxes.joined(separator: ", ")))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text(group.denominatorLabel)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("training.grpo.rollout-group.denominator")
                .accessibilityLabel(
                    Text("Rollout denominator preserves every attempt. \(group.denominatorLabel). Failed, timed-out and empty rollouts are never dropped.")
                )
            Text(group.advantageSummary)
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("training.grpo.rollout-group.advantages")
                .accessibilityLabel(Text("Group-relative advantages \(group.advantageSummary)."))
            HStack(spacing: 8) {
                Text("degenerate=\(group.degenerate)")
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.rollout-group.degenerate")
                Text(group.degeneratePolicy)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                    .accessibilityIdentifier("training.grpo.rollout-group.degenerate-policy-badge")
                if let reason = group.degenerateReason {
                    Text("reason=\(reason)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                Text("rollout tokens=\(group.rolloutTokensUsed)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(
                Text("Degenerate group \(group.degenerate). Policy \(group.degeneratePolicy). \(group.degenerateReason ?? "No degenerate reason."). Rollout tokens used \(group.rolloutTokensUsed).")
            )
            Text("kl_estimator=\(group.klEstimator) · kl_coef=0 → \(group.klAbsentReason)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.grpo.rollout-group.kl-absent")
            Divider()
            ForEach(group.samples.indices, id: \.self) { index in
                rolloutRow(index: index, sample: group.samples[index])
            }
            if group.samples.isEmpty {
                Text("No rollouts recorded yet. Each group samples group_size attempts and keeps every attempt in the denominator.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            Label(
                "Independent synthetic-world evaluator is authoritative: proxy reward shortcuts that claim done without changing isolated world state are rejected. Zero live desktop handles enter reward endpoints.",
                systemImage: "checkmark.shield"
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("training.grpo.rollout-group.reward-hacking-notice")
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.grpo.rollout-group")
        .accessibilityLabel(
            Text("GRPO rollout group view. \(L4Isolation.badge). \(group.denominatorLabel). Group-relative advantages and degenerate-group handling with update skipped \(group.updateSkipped).")
        )
        .accessibilityHint(
            Text("Inspect each rollout status, reward, token mask and old-policy log-probability without dropping failed, timed-out or empty attempts.")
        )
    }

    @ViewBuilder
    private func rolloutRow(index: Int, sample: GRPORolloutSampleSnapshot) -> some View {
        let advantage = index < group.advantages.count ? group.advantages[index] : nil
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Text("rollout \(index) · \(sample.statusLabel)")
                    .font(.system(size: 11, weight: .semibold))
                Spacer()
                Text("reward=\(GRPODisplay.decimal(sample.reward, places: 4)) \(sample.rewardUnits)")
                    .font(.system(size: 10, design: .monospaced))
            }
            HStack(spacing: 8) {
                Text("tokens=\(sample.tokenCount) · \(sample.maskSummary)")
                    .font(.system(size: 10, design: .monospaced))
                Text("old_logprob_sum=\(GRPODisplay.decimal(sample.oldLogprobSum, places: 4)) \(group.logprobUnits)")
                    .font(.system(size: 10, design: .monospaced))
                if let advantageValue = advantage {
                    Text("A=\(GRPODisplay.decimal(advantageValue, places: 4))")
                        .font(.system(size: 10, design: .monospaced))
                }
            }
            .foregroundStyle(.secondary)
            if !sample.completionText.isEmpty {
                Text("completion=\"\(sample.completionText)\"")
                    .font(.system(size: 10, design: .monospaced))
            }
            if !sample.verifierDetail.isEmpty {
                Text("verifier: \(sample.verifierDetail)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            if !sample.failureDetail.isEmpty {
                Text("failure preserved: \(sample.failureDetail)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
        .padding(8)
        .background(
            RoundedRectangle(cornerRadius: 6, style: .continuous)
                .fill(Color.accentColor.opacity(0.06))
        )
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.grpo.rollout.\(sample.id)")
        .accessibilityLabel(
            Text("Rollout \(index) \(sample.statusLabel), reward \(GRPODisplay.decimal(sample.reward, places: 4)) \(sample.rewardUnits), tokens \(sample.tokenCount), mask \(sample.maskSummary), old log-probability sum \(GRPODisplay.decimal(sample.oldLogprobSum, places: 4)) nats, advantage \(advantage.map { GRPODisplay.decimal($0, places: 4) } ?? "unavailable").")
        )
        .accessibilityHint(
            Text("Every attempt, including failed, timed-out and empty rollouts, stays in the group statistics and evaluation denominator.")
        )
    }
}

extension GRPORolloutSampleSnapshot {
    public static let syntheticFixture: [GRPORolloutSampleSnapshot] = [
        GRPORolloutSampleSnapshot(id: "s-000", status: "completed", completionText: "A", reward: 1.0, tokenCount: 1, oldLogprobSum: -0.6931, tokenMask: [true], verifierPassed: true, verifierDetail: "verdict=verified_completion"),
        GRPORolloutSampleSnapshot(id: "s-001", status: "completed", completionText: "B", reward: 0.0, tokenCount: 1, oldLogprobSum: -0.6931, tokenMask: [true], verifierPassed: false, verifierDetail: "verdict=false_completion"),
        GRPORolloutSampleSnapshot(id: "s-002", status: "timeout", completionText: "", reward: 0.0, tokenCount: 0, oldLogprobSum: 0.0, tokenMask: [], verifierPassed: false, failureDetail: "sampling wall budget exceeded", failureFloorApplied: true),
        GRPORolloutSampleSnapshot(id: "s-003", status: "empty", completionText: "", reward: 0.0, tokenCount: 0, oldLogprobSum: 0.0, tokenMask: [], verifierPassed: false, failureDetail: "completion produced zero tokens", failureFloorApplied: true)
    ]
}
