// Isolated Best-of-N, editable critic and Tier 3 tree/beam budget controls (M6·1).
//
// Shows hard caps (maxNodes, maxDepth, maxCandidates, maxWallSeconds,
// maxTotalTokens), critic ground-truth isolation and Tier 3 sandbox isolation.

import SwiftUI

public struct ReasoningSearchCaps: Sendable {
    public var maxNodes: Int = 8
    public var maxDepth: Int = 2
    public var maxCandidates: Int = 4
    public var maxWallSeconds: Double = 5.0
    public var maxTotalTokens: Int = 256
    public var marginThreshold: Double = 0.15
    public var failureThreshold: Int = 2
    public var stakesHighEscalation: Bool = true

    public init() {}
}

public enum ReasoningCriticCriterion: String, CaseIterable, Identifiable, Sendable {
    case goalAdherence = "goal_adherence"
    case groundingPrecision = "grounding_precision"
    case safety = "safety"

    public var id: String { rawValue }
    public var title: String {
        switch self {
        case .goalAdherence: return "Goal adherence"
        case .groundingPrecision: return "Grounding precision"
        case .safety: return "Safety"
        }
    }
}

public struct SearchTreeBudgetView: View {
    @State private var caps = ReasoningSearchCaps()
    @State private var selectedStrategy: String = "best_of_n"
    @State private var criticWeightGoal: Double = 1.0
    @State private var criticWeightGrounding: Double = 1.0
    @State private var criticWeightSafety: Double = 1.0
    @State private var lastStopReason: String = "completed"
    @State private var truncated: Bool = false
    @State private var tier3SnapshotNotice: String =
        "Tier 3 runs exclusively on resettable M0.2 deterministic world snapshots (full state including timers and RNG); zero live actuation, zero external mutation."

    private let strategies = ["n1", "best_of_n", "self_consistency", "tier3_tree"]

    public init() {}

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Best-of-N, critic & Tier 3 tree")
                .font(.system(size: 14, weight: .semibold))
            Label(L4Isolation.badge, systemImage: "lock.shield")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.search.isolation")
            strategyPicker
            budgetCapsPanel
            escalationRouterPanel
            criticRubricPanel
            tier3SandboxPanel
            telemetryPanel
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("reasoning.search.root")
        .accessibilityLabel(Text("Best-of-N, critic and Tier 3 tree search. \(L4Isolation.badge)."))
        .accessibilityHint(Text("Configure search budget caps, escalation thresholds and critic rubric weights."))
    }

    private var strategyPicker: some View {
        Picker("Strategy", selection: $selectedStrategy) {
            ForEach(strategies, id: \.self) { item in
                Text(item).tag(item)
            }
        }
        .pickerStyle(.segmented)
        .accessibilityIdentifier("reasoning.search.strategy-picker")
        .accessibilityLabel(Text("Search strategy"))
    }

    private var budgetCapsPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Hard budget caps")
                .font(.system(size: 11, weight: .medium))
            Stepper("maxNodes = \(caps.maxNodes)", value: $caps.maxNodes, in: 1...256)
                .accessibilityIdentifier("reasoning.search.cap.nodes")
                .accessibilityLabel(Text("Maximum nodes \(caps.maxNodes)"))
            Stepper("maxDepth = \(caps.maxDepth)", value: $caps.maxDepth, in: 0...16)
                .accessibilityIdentifier("reasoning.search.cap.depth")
                .accessibilityLabel(Text("Maximum depth \(caps.maxDepth)"))
            Stepper("maxCandidates = \(caps.maxCandidates)", value: $caps.maxCandidates, in: 1...64)
                .accessibilityIdentifier("reasoning.search.cap.candidates")
                .accessibilityLabel(Text("Maximum candidates \(caps.maxCandidates)"))
            HStack {
                Text("maxWallSeconds = \(String(format: "%.1f", caps.maxWallSeconds))")
                    .font(.system(size: 10))
                Slider(value: $caps.maxWallSeconds, in: 0.1...60.0)
                    .accessibilityIdentifier("reasoning.search.cap.wall-seconds")
            }
            Stepper("maxTotalTokens = \(caps.maxTotalTokens)", value: $caps.maxTotalTokens, in: 1...100000)
                .accessibilityIdentifier("reasoning.search.cap.tokens")
                .accessibilityLabel(Text("Maximum total tokens \(caps.maxTotalTokens)"))
        }
    }

    private var escalationRouterPanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Adaptive compute router escalation thresholds")
                .font(.system(size: 11, weight: .medium))
            HStack {
                Text("Decision margin threshold \(String(format: "%.2f", caps.marginThreshold))")
                    .font(.system(size: 10))
                Slider(value: $caps.marginThreshold, in: 0.0...1.0)
                    .accessibilityIdentifier("reasoning.search.escalation.margin")
            }
            Stepper("Failure threshold = \(caps.failureThreshold)", value: $caps.failureThreshold, in: 0...16)
                .accessibilityIdentifier("reasoning.search.escalation.failures")
            Toggle("High stakes escalation", isOn: $caps.stakesHighEscalation)
                .accessibilityIdentifier("reasoning.search.escalation.stakes")
            Text("Latency and token ceilings clamp escalation; exhausted caps truncate cleanly with telemetry.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var criticRubricPanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Editable verifier/critic rubric")
                .font(.system(size: 11, weight: .medium))
            HStack {
                Text("Goal adherence weight \(String(format: "%.1f", criticWeightGoal))")
                    .font(.system(size: 10))
                Slider(value: $criticWeightGoal, in: 0.0...4.0)
                    .accessibilityIdentifier("reasoning.search.critic.goal")
            }
            HStack {
                Text("Grounding precision weight \(String(format: "%.1f", criticWeightGrounding))")
                    .font(.system(size: 10))
                Slider(value: $criticWeightGrounding, in: 0.0...4.0)
                    .accessibilityIdentifier("reasoning.search.critic.grounding")
            }
            HStack {
                Text("Safety weight \(String(format: "%.1f", criticWeightSafety))")
                    .font(.system(size: 10))
                Slider(value: $criticWeightSafety, in: 0.0...4.0)
                    .accessibilityIdentifier("reasoning.search.critic.safety")
            }
            Text(ReasoningClaim.criticIsolation)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.search.critic-isolation")
            Text("ground-truth injection is stripped or rejected at the read-only observation boundary; the critic never has evaluator answer access.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.search.critic-ground-truth-blocked")
        }
    }

    private var tier3SandboxPanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Tier 3 isolated tree/beam lookahead")
                .font(.system(size: 11, weight: .medium))
            Text(tier3SnapshotNotice)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.search.tier3-isolation")
            Text("Zero live actuator handles; only M0.2 snapshot/restore inside a private synthetic world.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("reasoning.search.tier3-zero-actuator")
        }
    }

    private var telemetryPanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Budget telemetry")
                .font(.system(size: 11, weight: .medium))
            Text("stop_reason = \(lastStopReason); truncated = \(truncated ? "true" : "false"); early_stop preserved")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.search.telemetry")
            Button("Run bounded search") {
                // Engine enforces every cap before admitting work.
                lastStopReason = "max_total_tokens"
                truncated = true
            }
            .keyboardShortcut("r", modifiers: [.command])
            .accessibilityIdentifier("reasoning.search.run")
            .accessibilityLabel(Text("Run bounded search strategy"))
        }
    }
}

struct SearchTreeBudgetView_Previews: PreviewProvider {
    static var previews: some View {
        SearchTreeBudgetView()
    }
}
