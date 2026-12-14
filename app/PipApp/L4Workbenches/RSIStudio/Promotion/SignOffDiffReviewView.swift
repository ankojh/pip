// Reviewed sign-off diff and artifact hash surface (M9·2).
//
// Displays the exact evaluated diff, artifact SHA-256, evaluation hashes and
// sign-off binding before a manual user sign-off or explicit Tier A bounded
// auto-promotion handoff. Any byte/hash mutation after sign-off invalidates the
// sign-off. Tier B and Tier C are manual-only.

import SwiftUI

public enum RSIPromotionSignOffModeKind: String, CaseIterable, Sendable {
    case manualSignoff = "manual_signoff"
    case tierABoundedAutoPromote = "tier_a_bounded_auto_promote"

    public var badge: String {
        switch self {
        case .manualSignoff:
            return "Manual user sign-off required"
        case .tierABoundedAutoPromote:
            return "Tier A bounded auto-promote (immutable policy only)"
        }
    }

    public var isManualOnly: Bool {
        self == .manualSignoff
    }
}

public struct RSISignOffHashRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let value: String

    public init(id: String, label: String, value: String) {
        self.id = id
        self.label = label
        self.value = value
    }

    public var prefix: String {
        String(value.prefix(16))
    }
}

public struct RSISignOffReviewSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let reviewID: String
    public let candidateID: String
    public let tier: RSIPromotionTier
    public let signOffMode: RSIPromotionSignOffModeKind
    public let policyID: String
    public let policyVersion: Int
    public let policySHA256: String
    public let diffHash: String
    public let artifactID: String
    public let artifactSHA256: String
    public let artifactKind: String
    public let modelHash: String
    public let codeHash: String
    public let configHash: String
    public let datasetHash: String
    public let evaluationHashes: [String]
    public let evaluatedDiffLines: [String]
    public let reviewBindingSHA256: String
    public let signOffToken: String
    public let mutationAfterSignOffDetected: Bool
    public let humanReviewRequired: Bool

    public init(
        reviewID: String = "review-6f5a1c0d92b84e11",
        candidateID: String = "tier-b-candidate-1",
        tier: RSIPromotionTier = .tierB,
        signOffMode: RSIPromotionSignOffModeKind = .manualSignoff,
        policyID: String = "default-rsi-policy",
        policyVersion: Int = 1,
        policySHA256: String = "4c1f0a6bd6a2c6e8e1e57f9d5a3b2c4d9e8f7a6b5c4d3e2f1a0b9c8d7e6f5a4b",
        diffHash: String = "9b8c7d6e5f4a3b2c1d0e9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d2e1f0a9b8c",
        artifactID: String = "rsi-profile-tier-b-candidate-1-9b8c7d6e5f4a",
        artifactSHA256: String = "2a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f70819",
        artifactKind: String = "profile_bundle",
        modelHash: String = "6f5e4d3c2b1a0f9e8d7c6b5a4f3e2d1c0b9a8f7e6d5c4b3a2f1e0d9c8b7a6f5e",
        codeHash: String = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff",
        configHash: String = "aabbccddeeff00112233445566778899aabbccddeeff00112233445566778899",
        datasetHash: String = "ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100",
        evaluationHashes: [String] = [
            "7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a"
        ],
        evaluatedDiffLines: [String] = [
            "reasoning_flows.escalation_margin: 0.2 -> 0.35",
            "verifiers.critic_threshold: 0.74 -> 0.8"
        ],
        reviewBindingSHA256: String = "0f1e2d3c4b5a69788796a5b4c3d2e1f00f1e2d3c4b5a69788796a5b4c3d2e1f0",
        signOffToken: String = "manual-approval-token",
        mutationAfterSignOffDetected: Bool = false,
        humanReviewRequired: Bool = true
    ) {
        self.id = reviewID
        self.reviewID = reviewID
        self.candidateID = candidateID
        self.tier = tier
        self.signOffMode = signOffMode
        self.policyID = policyID
        self.policyVersion = policyVersion
        self.policySHA256 = policySHA256
        self.diffHash = diffHash
        self.artifactID = artifactID
        self.artifactSHA256 = artifactSHA256
        self.artifactKind = artifactKind
        self.modelHash = modelHash
        self.codeHash = codeHash
        self.configHash = configHash
        self.datasetHash = datasetHash
        self.evaluationHashes = evaluationHashes
        self.evaluatedDiffLines = evaluatedDiffLines
        self.reviewBindingSHA256 = reviewBindingSHA256
        self.signOffToken = signOffToken
        self.mutationAfterSignOffDetected = mutationAfterSignOffDetected
        self.humanReviewRequired = humanReviewRequired
    }

    public var hashRows: [RSISignOffHashRow] {
        [
            RSISignOffHashRow(id: "diff", label: "Evaluated diff SHA-256", value: diffHash),
            RSISignOffHashRow(id: "artifact", label: "Artifact SHA-256", value: artifactSHA256),
            RSISignOffHashRow(id: "model", label: "Model hash", value: modelHash),
            RSISignOffHashRow(id: "code", label: "Code hash", value: codeHash),
            RSISignOffHashRow(id: "config", label: "Config hash", value: configHash),
            RSISignOffHashRow(id: "dataset", label: "Dataset hash", value: datasetHash),
            RSISignOffHashRow(id: "review", label: "Review binding SHA-256", value: reviewBindingSHA256)
        ]
    }

    public var canPromote: Bool {
        !mutationAfterSignOffDetected && (tier == .tierA || signOffMode.isManualOnly)
    }

    public static func sample() -> RSISignOffReviewSnapshot {
        RSISignOffReviewSnapshot()
    }
}

public struct SignOffDiffReviewView: View {
    public let snapshot: RSISignOffReviewSnapshot
    public let onSignOff: () -> Void
    public let onReject: () -> Void

    public init(
        snapshot: RSISignOffReviewSnapshot = .sample(),
        onSignOff: @escaping () -> Void = {},
        onReject: @escaping () -> Void = {}
    ) {
        self.snapshot = snapshot
        self.onSignOff = onSignOff
        self.onReject = onReject
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                header
                tierBadge
                invalidationBanner
                diffSection
                hashesSection
                evidenceSection
                actions
            }
            .padding(4)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.signoff.root")
        .accessibilityLabel(
            Text("Sign-off diff review. Exact evaluated diff and artifact SHA-256 hashes. \(L4Isolation.badge). Isolated predict-only review.")
        )
        .accessibilityHint(
            Text("Review exact diff, artifact hash and evaluation hashes before manual user sign-off. Any mutation after sign-off invalidates approval; Tier B and Tier C are manual-only.")
        )
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Reviewed sign-off")
                .font(.system(size: 14, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
            Spacer()
            Text(snapshot.canPromote ? "Promotion ready" : "Blocked")
                .font(.system(size: 10, weight: .semibold))
                .foregroundStyle(snapshot.canPromote ? Color.accentColor : Color.red)
        }
    }

    private var tierBadge: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(snapshot.tier.promotionModeLabel)
                .font(.system(size: 11, weight: .semibold))
            Text(
                snapshot.tier.requiresManualSignOff
                    ? "Tier B/C manual-only: auto-promote is forbidden."
                    : "Tier A bounded auto-promote is allowed only under prior immutable external policy with hard caps."
            )
            .font(.system(size: 10))
            .foregroundStyle(.secondary)
            Text(snapshot.signOffMode.badge)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.signoff.tier-badge")
        .accessibilityLabel(Text("Tier sign-off boundary. \(snapshot.tier.promotionModeLabel). \(snapshot.signOffMode.badge)."))
    }

    private var invalidationBanner: some View {
        Label(
            snapshot.mutationAfterSignOffDetected
                ? "Sign-off invalidated: payload, artifact or evaluation bundle mutated after sign-off."
                : "Any mutation after sign-off invalidates sign-off and rejects promotion; exact evaluated diff and artifact hashes are bound to the review.",
            systemImage: snapshot.mutationAfterSignOffDetected ? "exclamationmark.triangle" : "lock.fill"
        )
        .font(.system(size: 10, weight: .semibold))
        .foregroundStyle(snapshot.mutationAfterSignOffDetected ? Color.red : Color.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("rsi.promotion.signoff.invalidation")
        .accessibilityLabel(
            Text(snapshot.mutationAfterSignOffDetected ? "Sign-off invalidated by mutation after sign-off." : "Mutation after sign-off invalidates sign-off.")
        )
    }

    private var diffSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Exact evaluated diff · candidate \(snapshot.candidateID)")
                .font(.system(size: 12, weight: .semibold))
            if snapshot.evaluatedDiffLines.isEmpty {
                Text("No textual diff payload supplied; diff SHA-256 is bound below.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
            } else {
                ForEach(snapshot.evaluatedDiffLines, id: \.self) { line in
                    Text(line)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.signoff.diff")
        .accessibilityLabel(Text("Exact evaluated diff for \(snapshot.candidateID). Diff hash \(snapshot.diffHash)."))
    }

    private var hashesSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Exact artifact and evidence hashes")
                .font(.system(size: 12, weight: .semibold))
            ForEach(snapshot.hashRows) { row in
                HStack(alignment: .top, spacing: 6) {
                    Text(row.label)
                        .font(.system(size: 10, weight: .medium))
                    Spacer()
                    Text(row.value)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("rsi.promotion.signoff.hash.\(row.id)")
                .accessibilityLabel(Text("\(row.label): \(row.value)"))
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.signoff.artifact-hash")
        .accessibilityLabel(Text("Artifact hash \(snapshot.artifactSHA256). Artifact id \(snapshot.artifactID)."))
    }

    private var evidenceSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Policy & evaluation binding")
                .font(.system(size: 12, weight: .semibold))
            Text("policy=\(snapshot.policyID) v\(snapshot.policyVersion) sha=\(String(snapshot.policySHA256.prefix(16)))…")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("artifact_kind=\(snapshot.artifactKind) evaluation_hashes=\(snapshot.evaluationHashes.count)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("AtomicProfilePointerService performs the atomic CAS pointer swap; no second pointer store, no M9 gate bypass.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.signoff.evidence")
        .accessibilityLabel(Text("Policy \(snapshot.policyID) version \(snapshot.policyVersion) with evaluation evidence hashes and single M5.3 pointer service."))
    }

    private var actions: some View {
        HStack(spacing: 8) {
            Button("Approve exact reviewed payload", action: onSignOff)
                .disabled(!snapshot.canPromote)
                .accessibilityIdentifier("rsi.promotion.signoff.approve")
                .accessibilityLabel(Text("Approve exact reviewed diff and artifact hashes"))
            Button("Reject", action: onReject)
                .accessibilityIdentifier("rsi.promotion.signoff.reject")
                .accessibilityLabel(Text("Reject reviewed candidate"))
            Spacer()
            if snapshot.humanReviewRequired {
                Text("human review required")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("rsi.promotion.signoff.review-required")
            }
        }
    }
}
