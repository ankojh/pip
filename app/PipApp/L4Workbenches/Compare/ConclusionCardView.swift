// Immutable conclusion card: prediction, observed effect, valid-null policy,
// interpretation limits (stochasticity & cross-model), follow-up hypothesis,
// exact trial IDs and experiment manifest hash (M5·4).

import SwiftUI

public struct CompareConclusionRecord: Equatable, Sendable {
    public let id: String
    public let lessonID: String?
    public let compareID: String?
    public let prediction: String
    public let observedEffect: String
    public let nullResultIsValid: Bool
    public let nullResultObserved: Bool
    public let interpretationLimits: [String]
    public let followUpHypothesis: String?
    public let trialIDs: [String]
    public let experimentManifestHash: String
    public let experimentResultHash: String?
    public let recordHash: String
    public let redactionCount: Int

    public var crossModelLimitPresent: Bool {
        interpretationLimits.contains {
            $0.lowercased().contains("cross-model") || $0.lowercased().contains("does not reveal")
        }
    }

    public var stochasticLimitPresent: Bool {
        interpretationLimits.contains {
            $0.lowercased().contains("stochastic") || $0.lowercased().contains("seed")
        }
    }

    public init(
        id: String,
        lessonID: String? = nil,
        compareID: String? = nil,
        prediction: String,
        observedEffect: String,
        nullResultIsValid: Bool,
        nullResultObserved: Bool,
        interpretationLimits: [String],
        followUpHypothesis: String? = nil,
        trialIDs: [String],
        experimentManifestHash: String,
        experimentResultHash: String? = nil,
        recordHash: String,
        redactionCount: Int
    ) {
        self.id = id
        self.lessonID = lessonID
        self.compareID = compareID
        self.prediction = prediction
        self.observedEffect = observedEffect
        self.nullResultIsValid = nullResultIsValid
        self.nullResultObserved = nullResultObserved
        self.interpretationLimits = interpretationLimits
        self.followUpHypothesis = followUpHypothesis
        self.trialIDs = trialIDs
        self.experimentManifestHash = experimentManifestHash
        self.experimentResultHash = experimentResultHash
        self.recordHash = recordHash
        self.redactionCount = redactionCount
    }

    public static func sample() -> CompareConclusionRecord {
        CompareConclusionRecord(
            id: "concl-63cad3777e20d8ba",
            lessonID: "agent.context-block-ablation.reference-v1",
            compareID: "compare-context-ablation-ref-v1",
            prediction: "Dropping the targeted block flips the reference decision and lowers verified completion while controls preserve it.",
            observedEffect: "verdict=regressed; finalist=baseline; clusters=5; intervention vs baseline: verified_completion_rate delta=-1.0000 direction=regressed (bootstrap [-1.0000, -1.0000]); preserved_issues=0",
            nullResultIsValid: true,
            nullResultObserved: false,
            interpretationLimits: [
                "CPU NumPy deterministic reference repeats exactly for fixed seed, weights, input and dtype; stochastic sampling requires explicit seeds.",
                "Cross-model comparison names both models: research transformer and everyday VLM. It does not reveal everyday VLM hidden internals."
            ],
            followUpHypothesis: "Test a second matched unrelated block on an additional fresh frozen template.",
            trialIDs: ["trial-0123456789abcdef", "trial-fedcba9876543210"],
            experimentManifestHash: "9f2c4e1a7b8d6c5f4e3d2c1b0a99887766554433221100ffeeddccbbaa998877",
            experimentResultHash: "3a4b5c6d7e8f9012a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a",
            recordHash: "c0ffee1234567890abcdef1234567890abcdef1234567890abcdef1234567890",
            redactionCount: 0
        )
    }
}

public struct ConclusionCardView: View {
    @Environment(\.pipComparePromotionStore) private var liveStore
    public let record: CompareConclusionRecord

    public init(record: CompareConclusionRecord = .sample()) {
        self.record = record
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                if let liveStore {
                    PipCompareLiveConclusionPanel(store: liveStore)
                }
                header
                badges
                fieldBlock("Prediction", record.prediction, identifier: "compare.conclusion.prediction")
                fieldBlock("Observed effect", record.observedEffect, identifier: "compare.conclusion.observed")
                limitsBlock
                followUpBlock
                linkageBlock
                redactionBlock
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .topLeading)
            .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.08)))
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.conclusion.root")
        .accessibilityLabel(
            Text("Isolated predict-only immutable conclusion card. \(L4Isolation.badge). Prediction, observed effect, interpretation limits, trial IDs and manifest hash.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Immutable conclusion record")
                .font(.system(size: 13, weight: .semibold))
            Text(record.id)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Spacer()
            Text("hash \(CompareDisplay.prefix(record.recordHash, length: 12))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.conclusion.record-hash")
        }
    }

    private var badges: some View {
        VStack(alignment: .leading, spacing: 4) {
            if record.nullResultObserved || record.nullResultIsValid {
                Label(
                    record.nullResultObserved
                        ? "Valid null result: no-change intervention recorded as a first-class finding"
                        : "Null results are valid findings and never forced into an effect",
                    systemImage: "equal.circle"
                )
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.conclusion.null-badge")
                .accessibilityLabel(Text("Valid null result badge. Null results are valid findings."))
            }
            if record.crossModelLimitPresent {
                Label(
                    "Cross-model limit badge: names both models and states one model does not reveal the other's hidden internals.",
                    systemImage: "exclamationmark.triangle"
                )
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.orange)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("compare.conclusion.cross-model-badge")
                .accessibilityLabel(Text("Cross-model limit badge. One model does not reveal the other's hidden internals."))
            }
            if record.stochasticLimitPresent {
                Label("Stochasticity/seed limit is named in interpretation limits.", systemImage: "die.face.5")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("compare.conclusion.stochastic-badge")
            }
        }
    }

    private func fieldBlock(_ title: String, _ text: String, identifier: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(text)
                .font(.system(size: 11))
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier(identifier)
        .accessibilityLabel(Text("\(title): \(text)"))
    }

    private var limitsBlock: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Interpretation limits (stochasticity & cross-model)")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
            ForEach(record.interpretationLimits, id: \.self) { limit in
                Text("• \(limit)")
                    .font(.system(size: 10))
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("compare.conclusion.limits")
        .accessibilityLabel(
            Text("Interpretation limits: \(record.interpretationLimits.joined(separator: "; "))")
        )
    }

    private var followUpBlock: some View {
        Group {
            if let followUp = record.followUpHypothesis {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Follow-up hypothesis")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(.secondary)
                    Text(followUp)
                        .font(.system(size: 10))
                        .fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("compare.conclusion.follow-up")
                .accessibilityLabel(Text("Follow-up hypothesis: \(followUp)"))
            }
        }
    }

    private var linkageBlock: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Linked immutable trials & experiment manifest")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(.secondary)
            Text("Trial IDs (\(record.trialIDs.count)): \(record.trialIDs.joined(separator: ", "))")
                .font(.system(size: 10, design: .monospaced))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("compare.conclusion.trials")
                .accessibilityLabel(Text("Linked trial IDs: \(record.trialIDs.joined(separator: ", "))"))
            Text("Experiment manifest sha256: \(record.experimentManifestHash)")
                .font(.system(size: 10, design: .monospaced))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("compare.conclusion.manifest")
                .accessibilityLabel(Text("Experiment manifest hash \(record.experimentManifestHash)"))
            if let resultHash = record.experimentResultHash {
                Text("Experiment result sha256: \(resultHash)")
                    .font(.system(size: 10, design: .monospaced))
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("compare.conclusion.result-hash")
            }
            if let lesson = record.lessonID {
                Text("Lesson: \(lesson)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
            if let compare = record.compareID {
                Text("Compare: \(compare)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            }
        }
    }

    private var redactionBlock: some View {
        HStack(spacing: 6) {
            Label("Redacted export: zero raw secrets/PII", systemImage: "eye.slash")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            Spacer()
            Text("redactions \(record.redactionCount)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("compare.conclusion.redaction")
        .accessibilityLabel(Text("Redacted export with zero raw secrets or personal data. Redaction count \(record.redactionCount)."))
    }
}

struct CompareConclusionCardView_Previews: PreviewProvider {
    static var previews: some View {
        ConclusionCardView()
    }
}
