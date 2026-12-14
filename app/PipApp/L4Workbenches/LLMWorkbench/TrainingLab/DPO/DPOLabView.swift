// L4 DPO Preference Lab root view (M8·2).
//
// Self-contained SwiftUI (no native capture, actuator or permission module).
// Shows the named DPO equation and log-probability axes, the explicit
// beta-is-not-measured-KL notice, frozen reference identity, preference pair
// masks/firewall status, KL estimator or absent reason, and the held-out
// validation vs M9-gated promotion boundary.

import SwiftUI

public enum DPOLabRegistration {
    public static let owningTicket = "M8·2"
    public static let disclosureLevel = "L4"
    public static let registrationID = "training.dpo"
    public static let apiVersion = "m8.2.dpo.v1"
    public static let lossDefinition = "dpo_sigmoid_pairwise_logratio"
    public static let referenceFrozen = true
    public static let referenceUpdatedByOptimizer = false
    public static let betaIsMeasuredKL = false
    public static let noAutoPromotion = true
    public static let heldOutValidationGrantsPromotion = false
    public static let promotionService = "m5.3.AtomicProfilePointerService"
}

public struct DPOFrozenReferenceSnapshot: Equatable, Sendable {
    public let checkpointID: String
    public let revision: String
    public let weightsSHA256: String
    public let tokenizerID: String
    public let datasetSHA256: String
    public let frozen: Bool
    public let updatedByOptimizer: Bool

    public init(
        checkpointID: String = "",
        revision: String = "",
        weightsSHA256: String = "",
        tokenizerID: String = "",
        datasetSHA256: String = "",
        frozen: Bool = true,
        updatedByOptimizer: Bool = false
    ) {
        self.checkpointID = checkpointID
        self.revision = revision
        self.weightsSHA256 = weightsSHA256
        self.tokenizerID = tokenizerID
        self.datasetSHA256 = datasetSHA256
        self.frozen = frozen
        self.updatedByOptimizer = updatedByOptimizer
    }

    public var shortSHA: String {
        TrainingDisplay.prefix(weightsSHA256)
    }

    public var summary: String {
        "\(checkpointID)@\(revision) · sha256 \(shortSHA)… · tok \(tokenizerID)"
    }
}

public struct DPOKLStatusSnapshot: Equatable, Sendable {
    public let measured: Bool
    public let estimator: String?
    public let valueNats: Double?
    public let units: String?
    public let absentReason: String?

    public init(
        measured: Bool = false,
        estimator: String? = nil,
        valueNats: Double? = nil,
        units: String? = nil,
        absentReason: String? = "KL divergence was not explicitly computed; beta is not a measured KL value"
    ) {
        self.measured = measured
        self.estimator = estimator
        self.valueNats = valueNats
        self.units = units
        self.absentReason = absentReason
    }

    public var summary: String {
        if measured, let estimator, let valueNats, let units {
            return "KL measured (\(estimator)): \(TrainingDisplay.decimal(valueNats)) \(units)"
        }
        let reason = absentReason ?? "explicit absent reason unavailable"
        return "KL not measured: \(reason)"
    }
}

public struct DPOLabView: View {
    public static let owningTicket = DPOLabRegistration.owningTicket
    public static let disclosureLevel = DPOLabRegistration.disclosureLevel

    public let beta: Double
    public let reference: DPOFrozenReferenceSnapshot
    public let klStatus: DPOKLStatusSnapshot
    public let pairs: [DPOPreferencePairSnapshot]
    public let validationSummary: String
    public let onPause: () -> Void
    public let onStop: () -> Void
    public let onResume: () -> Void

    public init(
        beta: Double = 0.1,
        reference: DPOFrozenReferenceSnapshot = DPOFrozenReferenceSnapshot(),
        klStatus: DPOKLStatusSnapshot = DPOKLStatusSnapshot(),
        pairs: [DPOPreferencePairSnapshot] = [],
        validationSummary: String = "Held-out sandbox_validation evaluation not run yet",
        onPause: @escaping () -> Void = {},
        onStop: @escaping () -> Void = {},
        onResume: @escaping () -> Void = {}
    ) {
        self.beta = beta
        self.reference = reference
        self.klStatus = klStatus
        self.pairs = pairs
        self.validationSummary = validationSummary
        self.onPause = onPause
        self.onStop = onStop
        self.onResume = onResume
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            frozenReferenceBadge
            DPOObjectiveCardView(beta: beta)
            PreferencePairInspectorView(pairs: pairs)
            klStatusCard
            promotionBoundary
            controls
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.dpo.root")
        .accessibilityLabel(
            Text("DPO Preference Lab. \(L4Isolation.badge). Isolated predict-only DPO research. Beta \(TrainingDisplay.decimal(beta)). Frozen reference \(reference.summary). \(klStatus.summary). Held-out validation does not grant live promotion.")
        )
        .accessibilityHint(
            Text("Inspect the exact DPO objective and axes, prompt-masked response-supervised preference pairs, frozen reference identity, honest KL status and the M9-gated promotion boundary.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("DPO Preference Lab")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityIdentifier("training.dpo.isolation-badge")
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(DPOLabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M8·2"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only DPO: zero live desktop input. Base weights and the frozen reference model stay immutable; updates happen only on cloned M7·2 artifacts or LoRA adapters inside private local storage.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("training.dpo.isolation-banner")
        .accessibilityLabel(
            Text("Isolated predict-only DPO with zero live desktop input, immutable base weights and a frozen reference model.")
        )
    }

    private var frozenReferenceBadge: some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Image(systemName: "snowflake")
                Text("Frozen reference model")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                Text(reference.frozen ? "reference_frozen = true" : "reference_frozen = false")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(reference.frozen ? Color.accentColor : Color.red)
            }
            Text(reference.summary)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("reference_updated_by_optimizer = \(reference.updatedByOptimizer ? "true" : "false") · dataset_sha256 \(TrainingDisplay.prefix(reference.datasetSHA256))…")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.dpo.reference-badge")
        .accessibilityLabel(
            Text("Frozen reference model \(reference.summary). Reference frozen \(reference.frozen), updated by optimizer \(reference.updatedByOptimizer).")
        )
    }

    private var klStatusCard: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Measured KL status")
                .font(.system(size: 12, weight: .semibold))
            Text(klStatus.summary)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
            Text("beta is NOT a measured KL divergence; KL is recorded only with an explicit estimator name (for example schulman_k1_nats or schulman_k3_nats) and nats units, otherwise an absent_reason is shown.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.dpo.kl-status")
        .accessibilityLabel(Text("KL status. \(klStatus.summary). Beta is not a measured KL divergence."))
    }

    private var promotionBoundary: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Held-out promotion boundary")
                .font(.system(size: 12, weight: .semibold))
            Text("No training result auto-promotes. Held-out validation on the non-frozen sandbox_validation split does not grant live promotion; optional promotion requires an external policy and M9 release gate and delegates exclusively to M5·3 AtomicProfilePointerService through the M8·1 TrainingPromotionService, with one-click rollback.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text(validationSummary)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.dpo.promotion-boundary")
        .accessibilityLabel(
            Text("Held-out promotion boundary. No auto-promotion. Held-out validation does not grant live promotion; M9 release gate, external policy and M5.3 AtomicProfilePointerService are required.")
        )
    }

    private var controls: some View {
        HStack(spacing: 8) {
            Button("Pause") {
                onPause()
            }
            .keyboardShortcut("p", modifiers: [.command, .shift])
            .accessibilityIdentifier("training.dpo.pause")
            .accessibilityLabel(Text("Pause DPO training after the current step"))
            Button("Stop") {
                onStop()
            }
            .keyboardShortcut(".", modifiers: [.command])
            .accessibilityIdentifier("training.dpo.stop")
            .accessibilityLabel(Text("Stop and cancel DPO training"))
            Button("Resume") {
                onResume()
            }
            .keyboardShortcut("r", modifiers: [.command, .shift])
            .accessibilityIdentifier("training.dpo.resume")
            .accessibilityLabel(Text("Resume DPO training from the last valid checkpoint"))
            Spacer()
            Text(DPOLabRegistration.lossDefinition)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }
}
