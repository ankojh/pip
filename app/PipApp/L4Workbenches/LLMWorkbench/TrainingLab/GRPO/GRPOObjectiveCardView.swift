// Pinned GRPO objective card (M8·3, L4 Training Lab, synthetic actions only).
//
// Self-contained SwiftUI: no native capture, actuator, permission or IPC module.
// Surfaces the pinned DeepSeekMath-style GRPO variant, tensor axes and units,
// old/current/frozen-reference policy identities, degenerate-group policy badge,
// honest KL estimator/absent-reason display and the reward-hacking notice.

import SwiftUI

public struct GRPOObjectiveCardView: View {
    public let liveMetric: GRPOMetricPoint?
    public let liveMode: Bool
    public let variantID: String
    public let algorithmReference: String
    public let advantageFormula: String
    public let surrogateFormula: String
    public let klFormula: String
    public let clipEpsilon: Double
    public let klCoef: Double
    public let klEstimator: String
    public let klAbsentReason: String
    public let sequenceAxes: [String]
    public let maskAxes: [String]
    public let tokenAxis: String
    public let units: [String]
    public let oldPolicyIdentity: String
    public let currentPolicyIdentity: String
    public let referencePolicyIdentity: String
    public let degeneratePolicy: String
    public let degeneratePolicyIsDefault: Bool
    public let independentWorldEvaluatorAuthority: String

    public init(
        variantID: String = "deepseekmath_grpo_group_relative_clip_v1",
        algorithmReference: String = "Shao et al., 2024 DeepSeekMath GRPO",
        advantageFormula: String = "A_i = (R_i - mean_G(R)) / (std_G(R) + eps)",
        surrogateFormula: String = "L_surr = -mean_active_tokens(min(r_t*A_i, clip(r_t, 1-eps, 1+eps)*A_i))",
        klFormula: String = "k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1",
        clipEpsilon: Double = 0.2,
        klCoef: Double = 0.0,
        klEstimator: String = "schulman_k3_nats",
        klAbsentReason: String = "kl_coef=0: frozen-reference KL penalty is absent, so no KL estimator is applied and kl_divergence is reported as 0 nats",
        sequenceAxes: [String] = ["group", "seq"],
        maskAxes: [String] = ["group", "sequence"],
        tokenAxis: String = "vocab",
        units: [String] = ["reward_units", "nats"],
        oldPolicyIdentity: String = "old policy pi_old: rollout-time policy snapshot with recorded per-token log-probabilities",
        currentPolicyIdentity: String = "current policy pi_theta: trainable cloned or LoRA backend updated by the optimizer",
        referencePolicyIdentity: String = "frozen reference policy pi_ref: immutable base copy, never updated by the optimizer",
        degeneratePolicy: String = "skip_update",
        degeneratePolicyIsDefault: Bool = true,
        independentWorldEvaluatorAuthority: String = "pip_eval.independent_evaluator",
        liveMode: Bool = false,
        liveMetric: GRPOMetricPoint? = nil
    ) {
        self.liveMode = liveMode
        self.liveMetric = liveMetric
        self.variantID = variantID
        self.algorithmReference = algorithmReference
        self.advantageFormula = advantageFormula
        self.surrogateFormula = surrogateFormula
        self.klFormula = klFormula
        self.clipEpsilon = clipEpsilon
        self.klCoef = klCoef
        self.klEstimator = klEstimator
        self.klAbsentReason = klAbsentReason
        self.sequenceAxes = sequenceAxes
        self.maskAxes = maskAxes
        self.tokenAxis = tokenAxis
        self.units = units
        self.oldPolicyIdentity = oldPolicyIdentity
        self.currentPolicyIdentity = currentPolicyIdentity
        self.referencePolicyIdentity = referencePolicyIdentity
        self.degeneratePolicy = degeneratePolicy
        self.degeneratePolicyIsDefault = degeneratePolicyIsDefault
        self.independentWorldEvaluatorAuthority = independentWorldEvaluatorAuthority
    }

    public var body: some View {
        if liveMode {
            liveBody
        } else {
            sampleBody
        }
    }

    private var liveBody: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("GRPO objective").font(.headline)
            Text(advantageFormula).font(.system(size: 10, design: .monospaced))
            Text(surrogateFormula).font(.system(size: 10, design: .monospaced))
            Text("β \(GRPODisplay.decimal(klCoef)) · frozen reference: base model with adapter off")
                .font(.system(size: 10))
            if let metric = liveMetric, let kl = metric.klDivergence {
                Text("Measured sampled KL: \(GRPODisplay.decimal(kl, places: 6)) \(metric.klUnits ?? "") · \(metric.klEstimator ?? "")")
                    .font(.system(size: 10, design: .monospaced))
                Text(metric.klSamplingProvenance ?? "Sampling provenance not reported.")
                    .font(.system(size: 10)).foregroundStyle(.secondary)
            } else {
                Text(liveMetric?.klAbsentReason ?? "KL has not been measured yet.")
                    .font(.system(size: 10)).foregroundStyle(.secondary)
            }
        }
        .accessibilityIdentifier("training.grpo.objective.live")
    }

    private var sampleBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Text("Pinned GRPO variant")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                    .accessibilityIdentifier("training.grpo.objective.isolation-badge")
                    .accessibilityLabel(Text(L4Isolation.badge))
                Text("Synthetic-only reward worlds")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.grpo.objective.synthetic-only-badge")
            }
            Text(variantID)
                .font(.system(size: 11, design: .monospaced))
                .accessibilityIdentifier("training.grpo.objective.variant")
                .accessibilityLabel(Text("Pinned GRPO variant \(variantID). \(algorithmReference)."))
            Text(algorithmReference)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Divider()
            VStack(alignment: .leading, spacing: 4) {
                Text("Objective math")
                    .font(.system(size: 12, weight: .semibold))
                Text(advantageFormula)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.objective.advantage-formula")
                Text(surrogateFormula)
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.objective.surrogate-formula")
                Text("clip_epsilon=\(GRPODisplay.decimal(clipEpsilon, places: 4))")
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.objective.clip-epsilon")
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(
                Text("Pinned GRPO objective. Group-relative advantage \(advantageFormula). Clipped surrogate \(surrogateFormula). Clip epsilon \(GRPODisplay.decimal(clipEpsilon, places: 4)).")
            )
            VStack(alignment: .leading, spacing: 4) {
                Text("Tensor axes and units")
                    .font(.system(size: 12, weight: .semibold))
                Text("sequence axes: \(sequenceAxes.joined(separator: ", "))")
                    .font(.system(size: 10, design: .monospaced))
                Text("mask axes: \(maskAxes.joined(separator: ", "))")
                    .font(.system(size: 10, design: .monospaced))
                Text("token axis: \(tokenAxis)")
                    .font(.system(size: 10, design: .monospaced))
                Text("units: \(units.joined(separator: ", "))")
                    .font(.system(size: 10, design: .monospaced))
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("training.grpo.objective.axes-units")
            .accessibilityLabel(
                Text("Tensor axes and units. Sequence axes \(sequenceAxes.joined(separator: ", ")). Mask axes \(maskAxes.joined(separator: ", ")). Token axis \(tokenAxis). Units \(units.joined(separator: ", ")).")
            )
            VStack(alignment: .leading, spacing: 4) {
                Text("Policy identities")
                    .font(.system(size: 12, weight: .semibold))
                Text(oldPolicyIdentity)
                    .font(.system(size: 10))
                    .accessibilityIdentifier("training.grpo.objective.old-policy")
                Text(currentPolicyIdentity)
                    .font(.system(size: 10))
                    .accessibilityIdentifier("training.grpo.objective.current-policy")
                Text(referencePolicyIdentity)
                    .font(.system(size: 10))
                    .accessibilityIdentifier("training.grpo.objective.reference-policy")
                Text("reference_updated_by_optimizer=false · base_weights_immutable=true")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(
                Text("Policy identities. Old policy pi_old, current policy pi_theta, and frozen reference policy pi_ref. Reference is never updated by the optimizer.")
            )
            HStack(spacing: 8) {
                Text("Degenerate group policy")
                    .font(.system(size: 11, weight: .semibold))
                Text(degeneratePolicy)
                    .font(.system(size: 10, weight: .semibold, design: .monospaced))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                    .accessibilityIdentifier("training.grpo.objective.degenerate-policy-badge")
                    .accessibilityLabel(
                        Text("Degenerate group policy \(degeneratePolicy). Zero-variance groups and all-failed, timed-out or empty groups never divide by zero and skip the update by default.")
                    )
                if degeneratePolicyIsDefault {
                    Text("default")
                        .font(.system(size: 9, weight: .medium))
                        .foregroundStyle(.secondary)
                }
            }
            VStack(alignment: .leading, spacing: 3) {
                Text("Reference KL estimator")
                    .font(.system(size: 12, weight: .semibold))
                Text("kl_estimator=\(klEstimator) · kl_coef=\(GRPODisplay.decimal(klCoef, places: 4))")
                    .font(.system(size: 10, design: .monospaced))
                    .accessibilityIdentifier("training.grpo.objective.kl-estimator")
                if klCoef > 0.0 {
                    Text(klFormula)
                        .font(.system(size: 10, design: .monospaced))
                } else {
                    Text(klAbsentReason)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.grpo.objective.kl-absent-reason")
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(
                Text(klCoef > 0.0
                    ? "Reference KL estimator \(klEstimator) applies with coefficient \(GRPODisplay.decimal(klCoef, places: 4))."
                    : "Reference KL is absent. \(klAbsentReason).")
            )
            Label(
                "Reward-hacking guard: a proxy or editable reward that rewards a formatting or claim-done shortcut is not authoritative. The independent synthetic-world evaluator (\(independentWorldEvaluatorAuthority)) judges actual isolated world state and rejects candidates whose state is wrong. Reward endpoints never expose frozen-release ground truth or live desktop handles.",
                systemImage: "checkmark.shield"
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .accessibilityIdentifier("training.grpo.objective.reward-hacking-notice")
            .accessibilityLabel(
                Text("Reward hacking guard. Proxy rewards are not authoritative; the independent world evaluator rejects candidates with wrong actual world state. Synthetic worlds only, with no frozen-release ground truth and no live desktop handles.")
            )
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.grpo.objective")
        .accessibilityLabel(
            Text("GRPO objective card. \(L4Isolation.badge). Pinned variant \(variantID) with group-relative advantage, clipped importance ratio, explicit axes and units, policy identities, degenerate group policy \(degeneratePolicy), and honest KL estimator display. Synthetic-only reward worlds.")
        )
        .accessibilityHint(
            Text("Inspect the pinned GRPO math, axes, units, policy identities and reward-hacking guard before running a bounded training job.")
        )
    }
}

public enum GRPODisplay {
    public static func prefix(_ text: String, length: Int = 12) -> String {
        String(text.prefix(length))
    }

    public static func decimal(_ value: Double, places: Int = 6) -> String {
        let factor = powersOfTen(places)
        let rounded = (value * factor).rounded() / factor
        return "\(rounded)"
    }

    public static func oneDecimal(_ value: Double) -> String {
        let rounded = (value * 10.0).rounded() / 10.0
        return "\(rounded)"
    }

    private static func powersOfTen(_ places: Int) -> Double {
        var result = 1.0
        for _ in 0..<max(places, 0) {
            result *= 10.0
        }
        return result
    }
}
