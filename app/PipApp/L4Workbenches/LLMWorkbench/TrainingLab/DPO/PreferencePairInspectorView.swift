// Preference pair and supervised mask inspector with split-firewall status (M8·2).

import SwiftUI

public struct DPOPreferencePairSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let pairID: String
    public let promptTokens: Int
    public let chosenTokens: Int
    public let rejectedTokens: Int
    public let chosenSupervisedTokens: Int
    public let rejectedSupervisedTokens: Int
    public let templateFamily: String
    public let taskID: String
    public let lineageSHA256: String
    public let firewallPassed: Bool
    public let chosenRejectedDistinct: Bool

    public init(
        pairID: String,
        promptTokens: Int,
        chosenTokens: Int,
        rejectedTokens: Int,
        chosenSupervisedTokens: Int,
        rejectedSupervisedTokens: Int,
        templateFamily: String,
        taskID: String,
        lineageSHA256: String,
        firewallPassed: Bool = true,
        chosenRejectedDistinct: Bool = true
    ) {
        self.id = pairID
        self.pairID = pairID
        self.promptTokens = promptTokens
        self.chosenTokens = chosenTokens
        self.rejectedTokens = rejectedTokens
        self.chosenSupervisedTokens = chosenSupervisedTokens
        self.rejectedSupervisedTokens = rejectedSupervisedTokens
        self.templateFamily = templateFamily
        self.taskID = taskID
        self.lineageSHA256 = lineageSHA256
        self.firewallPassed = firewallPassed
        self.chosenRejectedDistinct = chosenRejectedDistinct
    }
}

public struct PreferencePairInspectorView: View {
    public let pairs: [DPOPreferencePairSnapshot]

    public init(pairs: [DPOPreferencePairSnapshot] = []) {
        self.pairs = pairs
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("Preference pairs & supervised masks")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
            }
            Text("Prompt tokens are masked 0 and response/END tokens are masked 1 over exact tokenization; examples exceeding max_seq_len fail closed. Swapped, duplicate, incomplete or token-identical pairs are rejected.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.pairs.mask-note")
                .accessibilityLabel(
                    Text("Prompt masked zero, response masked one. Swapped, duplicate, incomplete and token-identical pairs are rejected without silent truncation.")
                )
            Text("Zero-leakage firewall blocks exact sample content hash, task_id, provenance lineage hash and template-family / same-template-different-seed leakage. A pixel hash alone is insufficient.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.pairs.firewall-status")
                .accessibilityLabel(
                    Text("Split firewall blocks exact sample content hash, task identifier, provenance lineage hash and template family including same-template different-seed leakage. Pixel hash alone is insufficient.")
                )
            if pairs.isEmpty {
                Text("No preference pairs loaded.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.dpo.pairs.empty")
                    .accessibilityLabel(Text("No preference pairs loaded."))
            }
            ForEach(pairs) { pair in
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 6) {
                        Text(pair.pairID)
                            .font(.system(size: 11, weight: .medium, design: .monospaced))
                        Spacer()
                        Text(pair.firewallPassed ? "firewall passed" : "firewall blocked")
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(pair.firewallPassed ? Color.accentColor : Color.red)
                    }
                    Text("prompt_tokens=\(pair.promptTokens) chosen_tokens=\(pair.chosenTokens) rejected_tokens=\(pair.rejectedTokens) chosen_supervised=\(pair.chosenSupervisedTokens) rejected_supervised=\(pair.rejectedSupervisedTokens)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("template_family=\(pair.templateFamily) task_id=\(pair.taskID) lineage=\(TrainingDisplay.prefix(pair.lineageSHA256))… distinct=\(pair.chosenRejectedDistinct)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.dpo.preference-pair.\(pair.pairID)")
                .accessibilityLabel(
                    Text("Preference pair \(pair.pairID), prompt masked zero, response masked one, chosen supervised tokens \(pair.chosenSupervisedTokens), rejected supervised tokens \(pair.rejectedSupervisedTokens), firewall passed \(pair.firewallPassed).")
                )
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.dpo.pairs")
        .accessibilityLabel(
            Text("Preference pair inspector. \(L4Isolation.badge). Isolated predict-only research. Prompt masked zero, response masked one, split firewall enforced.")
        )
    }
}
