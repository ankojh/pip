// Named DPO objective card with explicit log-probability axes and beta notice (M8·2).

import SwiftUI

public struct DPOEquationAxis: Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let unit: String

    public init(id: String, label: String, unit: String) {
        self.id = id
        self.label = label
        self.unit = unit
    }
}

public struct DPOObjectiveCardView: View {
    public static let equation = "L_DPO(pi_theta; pi_ref) = -E_{(x, y_w, y_l)}[ log sigmoid( beta * ( log pi_theta(y_w|x)/pi_ref(y_w|x) - log pi_theta(y_l|x)/pi_ref(y_l|x) ) ) ]"
    public static let betaNotice = "beta scales the reference-relative preference objective; beta is NOT a measured KL divergence."
    public static let logprobSequenceAxes = "(batch, seq)"
    public static let maskAxes = "(batch, seq)"
    public static let tokenAxis = "vocab"
    public static let logprobUnits = "nats"

    public static let namedAxes: [DPOEquationAxis] = [
        DPOEquationAxis(
            id: "chosen_rejected",
            label: "Chosen vs rejected pair-side axis",
            unit: "pair side"
        ),
        DPOEquationAxis(
            id: "batch",
            label: "Sequence log-probability axis (batch, seq): batch",
            unit: "row"
        ),
        DPOEquationAxis(
            id: "seq",
            label: "Sequence log-probability axis (batch, seq): seq (prompt 0, response 1)",
            unit: "nats"
        ),
        DPOEquationAxis(
            id: "vocab",
            label: "Vocabulary token axis for log-softmax and target tokens",
            unit: "vocab index"
        ),
    ]

    public let beta: Double
    public let axes: [DPOEquationAxis]
    public let units: [String]
    /// P4·1: when non-nil the card reports the live per-step objective values
    /// streamed by `/v1/labs/training/dpo`.
    public let liveStore: PipDPOStore?

    public init(
        beta: Double = 0.1,
        axes: [DPOEquationAxis] = DPOObjectiveCardView.namedAxes,
        units: [String] = ["DPO loss nats", "sequence log-probability nats", "binary response mask"],
        liveStore: PipDPOStore? = nil
    ) {
        self.beta = beta
        self.axes = axes
        self.units = units
        self.liveStore = liveStore
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Text("DPO objective")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text("beta = \(TrainingDisplay.decimal(beta))")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            Text(DPOObjectiveCardView.equation)
                .font(.system(size: 11, design: .monospaced))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.objective.equation")
                .accessibilityLabel(
                    Text("Named DPO equation. Loss over chosen and rejected pairs with beta-scaled reference-relative log ratios.")
                )
            Text(DPOObjectiveCardView.betaNotice)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.objective.beta-notice")
                .accessibilityLabel(Text(DPOObjectiveCardView.betaNotice))
            Text("Log-probability axes \(DPOObjectiveCardView.logprobSequenceAxes) in \(DPOObjectiveCardView.logprobUnits); mask axes \(DPOObjectiveCardView.maskAxes); token axis \(DPOObjectiveCardView.tokenAxis).")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("training.dpo.objective.axes")
                .accessibilityLabel(
                    Text("Sequence log-probability axes batch and seq in nats, mask axes batch and seq, and token axis vocab.")
                )
            VStack(alignment: .leading, spacing: 2) {
                ForEach(axes) { axis in
                    HStack(spacing: 6) {
                        Text(axis.id)
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                        Text(axis.label)
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                        Spacer()
                        Text(axis.unit)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("training.dpo.objective.axis.\(axis.id)")
                    .accessibilityLabel(Text("Axis \(axis.id): \(axis.label), unit \(axis.unit)."))
                }
            }
            Text("Units: \(units.joined(separator: " · "))")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.dpo.objective.units")
                .accessibilityLabel(Text("Objective units: \(units.joined(separator: ", "))."))
            if let liveStore {
                LiveObjectiveReadout(store: liveStore)
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.dpo.objective")
        .accessibilityLabel(
            Text("DPO objective card. \(L4Isolation.badge). Isolated predict-only research. Beta scales the reference-relative preference objective and is not a measured KL divergence.")
        )
    }
}

// MARK: - P4·1 live objective readout (real /v1/labs/training/dpo metrics)

extension DPOObjectiveCardView {
    /// Per-step objective values exactly as the engine reported them. No value
    /// here is derived from `beta` or interpolated between steps.
    struct LiveObjectiveReadout: View {
        @ObservedObject var store: PipDPOStore

        var body: some View {
            VStack(alignment: .leading, spacing: 2) {
                if let latest = store.latestMetric {
                    Text("step \(latest.step)/\(latest.totalSteps) · dpo_loss=\(TrainingDisplay.decimal(latest.dpoLoss)) · chosen_reward=\(TrainingDisplay.decimal(latest.chosenReward)) · rejected_reward=\(TrainingDisplay.decimal(latest.rejectedReward))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.dpo.objective.live-values")
                        .accessibilityLabel(
                            Text("Live objective at step \(latest.step) of \(latest.totalSteps). DPO loss \(TrainingDisplay.decimal(latest.dpoLoss)). Chosen implicit reward \(TrainingDisplay.decimal(latest.chosenReward)). Rejected implicit reward \(TrainingDisplay.decimal(latest.rejectedReward)).")
                        )
                    Text("reward_margin=\(TrainingDisplay.decimal(latest.rewardMargin)) · win_accuracy=\(TrainingDisplay.decimal(latest.winAccuracy, places: 4)) · grad_norm=\(TrainingDisplay.decimal(latest.gradNorm))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.dpo.objective.live-margin")
                        .accessibilityLabel(
                            Text("Reward margin \(TrainingDisplay.decimal(latest.rewardMargin)) nats, win accuracy \(TrainingDisplay.decimal(latest.winAccuracy, places: 4)), gradient norm \(TrainingDisplay.decimal(latest.gradNorm)).")
                        )
                } else {
                    Text("No DPO step has been streamed yet; the values above describe the objective, not a measurement.")
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.dpo.objective.live-empty")
                        .accessibilityLabel(
                            Text("No DPO step has been streamed yet, so no measured objective value is shown.")
                        )
                }
            }
        }
    }
}
