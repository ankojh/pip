// L4 GRPO Training Lab container (M8·3, synthetic actions only).
//
// Self-contained SwiftUI: no native capture, actuator, permission or IPC module.
// Surfaces the pinned verifiable-reward GRPO variant, rollout groups with all
// preserved attempt statuses, degenerate-group policy, honest KL absence and
// the reward-hacking guard against independent synthetic-world evaluation.

import SwiftUI

public enum GRPOLabRegistration {
    public static let owningTicket = "M8·3"
    public static let disclosureLevel = "L4"
    public static let methodID = "grpo"
    public static let apiVersion = "m8.3.training.grpo.v1"
    public static let variantID = "deepseekmath_grpo_group_relative_clip_v1"
    public static let syntheticRewardWorldsOnly = true
    public static let liveDesktopHandlesAllowed = false
    public static let baseWeightsImmutable = true
    public static let quantizedBackwardEnabled = false
    public static let independentWorldEvaluatorAuthority = "pip_eval.independent_evaluator"
    public static let defaultDegeneratePolicy = "skip_update"
    public static let klAbsentAtZeroCoef = "kl_coef=0: frozen-reference KL penalty is absent, so no KL estimator is applied and kl_divergence is reported as 0 nats"
}

public struct GRPOLabBudgetSnapshot: Equatable, Sendable {
    public let maxSteps: Int
    public let maxWallSeconds: Double
    public let maxPeakMemoryBytes: Int
    public let maxDiskBytes: Int
    public let maxRolloutTokensPerJob: Int
    public let rolloutTokensUsed: Int

    public init(
        maxSteps: Int = 8,
        maxWallSeconds: Double = 120.0,
        maxPeakMemoryBytes: Int = 2_147_483_648,
        maxDiskBytes: Int = 268_435_456,
        maxRolloutTokensPerJob: Int = 2_048,
        rolloutTokensUsed: Int = 0
    ) {
        self.maxSteps = maxSteps
        self.maxWallSeconds = maxWallSeconds
        self.maxPeakMemoryBytes = maxPeakMemoryBytes
        self.maxDiskBytes = maxDiskBytes
        self.maxRolloutTokensPerJob = maxRolloutTokensPerJob
        self.rolloutTokensUsed = rolloutTokensUsed
    }

    public var summary: String {
        "steps=\(maxSteps) wall=\(GRPODisplay.oneDecimal(maxWallSeconds))s memory=\(Self.mebibytes(maxPeakMemoryBytes)) disk=\(Self.mebibytes(maxDiskBytes)) rollout_tokens=\(rolloutTokensUsed)/\(maxRolloutTokensPerJob)"
    }

    public static func mebibytes(_ bytes: Int) -> String {
        let mebibytes = (max(bytes, 0) + 1_048_575) / 1_048_576
        return "\(mebibytes) MiB"
    }
}

public struct GRPOLabView: View {
    public let objective: GRPOObjectiveCardView
    public let groups: [GRPORolloutGroupSnapshot]
    public let budget: GRPOLabBudgetSnapshot
    public let baseSHA256: String
    public let referenceSHA256: String
    public let currentSHA256: String
    public let onRun: () -> Void
    public let onPause: () -> Void
    public let onStop: () -> Void
    public let onResume: () -> Void

    public init(
        objective: GRPOObjectiveCardView = GRPOObjectiveCardView(),
        groups: [GRPORolloutGroupSnapshot] = [],
        budget: GRPOLabBudgetSnapshot = GRPOLabBudgetSnapshot(),
        baseSHA256: String = "",
        referenceSHA256: String = "",
        currentSHA256: String = "",
        onRun: @escaping () -> Void = {},
        onPause: @escaping () -> Void = {},
        onStop: @escaping () -> Void = {},
        onResume: @escaping () -> Void = {}
    ) {
        self.objective = objective
        self.groups = groups
        self.budget = budget
        self.baseSHA256 = baseSHA256
        self.referenceSHA256 = referenceSHA256
        self.currentSHA256 = currentSHA256
        self.onRun = onRun
        self.onPause = onPause
        self.onStop = onStop
        self.onResume = onResume
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            HStack(spacing: 10) {
                Text("base \(GRPODisplay.prefix(baseSHA256))…")
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.base-sha")
                Text("frozen reference \(GRPODisplay.prefix(referenceSHA256))…")
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.reference-sha")
                Text("current \(GRPODisplay.prefix(currentSHA256))…")
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.current-sha")
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(
                Text("Policy identities. Immutable base \(GRPODisplay.prefix(baseSHA256)). Frozen reference \(GRPODisplay.prefix(referenceSHA256)). Current trainable policy \(GRPODisplay.prefix(currentSHA256)).")
            )
            budgetRow
            controls
            objective
            Divider()
            VStack(alignment: .leading, spacing: 8) {
                Text("Rollout groups")
                    .font(.system(size: 13, weight: .semibold))
                if groups.isEmpty {
                    Text("No rollout groups yet. Run a bounded GRPO job to sample isolated verifiable-reward groups.")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                ForEach(groups) { group in
                    GRPORolloutGroupView(group: group)
                }
            }
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("training.grpo.groups")
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.grpo.root")
        .accessibilityLabel(
            Text("GRPO Training Lab. \(L4Isolation.badge). Synthetic-only verifiable-reward rollouts on isolated worlds with zero live desktop handles. Pinned variant \(GRPOLabRegistration.variantID), degenerate group policy \(GRPOLabRegistration.defaultDegeneratePolicy), honest KL absence, and reward-hacking rejection by the independent world evaluator.")
        )
        .accessibilityHint(
            Text("Run a bounded GRPO job within explicit step, wall-time, memory, disk and rollout-token caps, inspect every rollout group and objective detail, or pause, stop and resume safely.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("GRPO Training Lab")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityIdentifier("training.grpo.isolation-badge")
                .accessibilityLabel(Text(L4Isolation.badge))
            Text("Synthetic-only")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.grpo.synthetic-only-badge")
                .accessibilityLabel(Text("Synthetic-only isolated reward worlds; zero live desktop handles."))
            Spacer()
            Text("L4 · \(GRPOLabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M8·3"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only GRPO: zero live desktop input. Base and frozen-reference weights stay immutable; updates happen only on cloned M7·2 artifacts or LoRA adapters inside private local storage. Reward endpoints expose only allowed training/validation synthetic-world feedback and reject frozen-release ground truth and live desktop handles.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("training.grpo.isolation-banner")
        .accessibilityLabel(
            Text("Isolated predict-only GRPO with zero live desktop input, immutable base and frozen reference weights, and reward endpoints limited to allowed isolated synthetic worlds.")
        )
    }

    private var budgetRow: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Hard caps")
                .font(.system(size: 12, weight: .semibold))
            Text(budget.summary)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.grpo.budget")
        .accessibilityLabel(Text("Hard resource caps. \(budget.summary)."))
    }

    private var controls: some View {
        HStack(spacing: 8) {
            Button("Run GRPO") { onRun() }
                .keyboardShortcut("g", modifiers: [.command, .shift])
                .accessibilityIdentifier("training.grpo.run")
                .accessibilityLabel(Text("Run bounded GRPO training job"))
            Button("Pause") { onPause() }
                .keyboardShortcut("p", modifiers: [.command, .shift])
                .accessibilityIdentifier("training.grpo.pause")
                .accessibilityLabel(Text("Pause GRPO training after the current step"))
            Button("Stop") { onStop() }
                .keyboardShortcut(".", modifiers: [.command])
                .accessibilityIdentifier("training.grpo.stop")
                .accessibilityLabel(Text("Stop GRPO training safely; partial artifacts are never published"))
            Button("Resume") { onResume() }
                .keyboardShortcut("r", modifiers: [.command, .shift])
                .accessibilityIdentifier("training.grpo.resume")
                .accessibilityLabel(Text("Resume GRPO training from the last atomic checkpoint"))
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.grpo.controls")
    }
}
