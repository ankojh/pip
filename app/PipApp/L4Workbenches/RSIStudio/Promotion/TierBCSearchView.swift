// Tier B/C mutation adapters, Pareto archive and crossover search (M9·2).
//
// Shows Tier A baseline gating, bounded Tier B reasoning/routing/hook/verifier
// and Tier C WeightArtifactManifest/checkpoint adapters with exact SHA-256
// verification, complete-checkpoint fail-closed behavior, deterministic Pareto
// archive objectives and multi-parent crossover conflict handling.

import SwiftUI

public enum RSITierBCAdapterKind: String, CaseIterable, Identifiable, Sendable {
    case tierB = "tier_b"
    case tierC = "tier_c"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .tierB: return "Tier B · reasoning flows, routing, hooks, verifiers"
        case .tierC: return "Tier C · merged checkpoints, LoRA adapters, trained artifacts"
        }
    }

    public var promotionBoundary: String {
        switch self {
        case .tierB: return "Manual user sign-off required; auto-promote forbidden."
        case .tierC: return "Manual user sign-off plus full held-out release gate; auto-promote forbidden."
        }
    }
}

public struct RSIParetoArchivePoint: Identifiable, Equatable, Sendable {
    public let id: String
    public let candidateID: String
    public let primaryLift: Double
    public let costOrLatency: Double
    public let antiRegressionMargin: Double
    public let paretoRank: Int
    public let isFrontier: Bool

    public init(
        candidateID: String = "tier-b-candidate-a",
        primaryLift: Double = 0.42,
        costOrLatency: Double = 0.18,
        antiRegressionMargin: Double = 0.21,
        paretoRank: Int = 0,
        isFrontier: Bool = true
    ) {
        self.id = candidateID
        self.candidateID = candidateID
        self.primaryLift = primaryLift
        self.costOrLatency = costOrLatency
        self.antiRegressionMargin = antiRegressionMargin
        self.paretoRank = paretoRank
        self.isFrontier = isFrontier
    }
}

public struct RSITierBCSearchSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let adapterKind: RSITierBCAdapterKind
    public let tierABaselinePassed: Bool
    public let tierABaselineRequired: Bool
    public let maxCandidates: Int
    public let maxGenerations: Int
    public let maxWallClockMs: Int
    public let maxComputeUnits: Int
    public let artifactID: String
    public let artifactHash: String
    public let weightsSHA256: String
    public let baseWeightsSHA256: String
    public let configHash: String
    public let datasetHash: String
    public let codeHash: String
    public let partialCheckpointDetected: Bool
    public let partialCheckpointFailsClosed: Bool
    public let crossoverParents: [String]
    public let crossoverConflict: Bool
    public let crossoverConflictMessage: String
    public let paretoFront: [RSIParetoArchivePoint]

    public init(
        adapterKind: RSITierBCAdapterKind = .tierC,
        tierABaselinePassed: Bool = true,
        tierABaselineRequired: Bool = true,
        maxCandidates: Int = 4,
        maxGenerations: Int = 2,
        maxWallClockMs: Int = 600_000,
        maxComputeUnits: Int = 5_000_000,
        artifactID: String = "merge-c",
        artifactHash: String = "e23e1eac8c0f4b2a9d7e6f5a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c",
        weightsSHA256: String = "91a2b3c4d5e6f708192a3b4c5d6e7f8091a2b3c4d5e6f708192a3b4c5d6e7f809",
        baseWeightsSHA256: String = "aa11bb22cc33dd44ee55ff6600778899aa11bb22cc33dd44ee55ff6600778899",
        configHash: String = "55ee66ff7700881199aa22bb33cc44dd55ee66ff7700881199aa22bb33cc44dd",
        datasetHash: String = "778899aabbccddeeff00112233445566778899aabbccddeeff0011223344556677",
        codeHash: String = "11223344556677889900aabbccddeeff11223344556677889900aabbccddeeff",
        partialCheckpointDetected: Bool = false,
        partialCheckpointFailsClosed: Bool = true,
        crossoverParents: [String] = ["candidate-a", "candidate-b"],
        crossoverConflict: Bool = true,
        crossoverConflictMessage: String = "CrossoverConflictError: overlapping diff path reasoning_flows.escalation_margin requires explicit conflict resolution; locked safety surfaces are never silently merged.",
        paretoFront: [RSIParetoArchivePoint] = [
            RSIParetoArchivePoint(),
            RSIParetoArchivePoint(
                candidateID: "tier-b-candidate-b",
                primaryLift: 0.38,
                costOrLatency: 0.12,
                antiRegressionMargin: 0.24,
                paretoRank: 0,
                isFrontier: true
            )
        ]
    ) {
        self.id = "\(adapterKind.rawValue)-search"
        self.adapterKind = adapterKind
        self.tierABaselinePassed = tierABaselinePassed
        self.tierABaselineRequired = tierABaselineRequired
        self.maxCandidates = maxCandidates
        self.maxGenerations = maxGenerations
        self.maxWallClockMs = maxWallClockMs
        self.maxComputeUnits = maxComputeUnits
        self.artifactID = artifactID
        self.artifactHash = artifactHash
        self.weightsSHA256 = weightsSHA256
        self.baseWeightsSHA256 = baseWeightsSHA256
        self.configHash = configHash
        self.datasetHash = datasetHash
        self.codeHash = codeHash
        self.partialCheckpointDetected = partialCheckpointDetected
        self.partialCheckpointFailsClosed = partialCheckpointFailsClosed
        self.crossoverParents = crossoverParents
        self.crossoverConflict = crossoverConflict
        self.crossoverConflictMessage = crossoverConflictMessage
        self.paretoFront = paretoFront
    }

    public static func sample() -> RSITierBCSearchSnapshot {
        RSITierBCSearchSnapshot()
    }
}

public struct TierBCSearchView: View {
    public let snapshot: RSITierBCSearchSnapshot

    public init(snapshot: RSITierBCSearchSnapshot = .sample()) {
        self.snapshot = snapshot
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                header
                baselineGateBanner
                adapterCards
                boundsCard
                hashCard
                partialCheckpointCard
                paretoSection
                crossoverSection
            }
            .padding(4)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.search.root")
        .accessibilityLabel(
            Text("Tier B and Tier C search. Tier A baseline required before search; bounded caps; deterministic Pareto archive and multi-parent crossover. \(L4Isolation.badge). Isolated predict-only search view.")
        )
        .accessibilityHint(
            Text("Inspect Tier A baseline gating, exact artifact SHA-256 verification, complete checkpoint checks, Pareto frontier and crossover conflict handling.")
        )
    }

    private var header: some View {
        HStack(spacing: 8) {
            Text("Tier B/C adapters & search")
                .font(.system(size: 14, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
            Spacer()
            Text(snapshot.adapterKind.rawValue)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var baselineGateBanner: some View {
        Label(
            snapshot.tierABaselinePassed
                ? "Tier A baseline passed gates 1–4; Pareto archive and multi-parent crossover search unlocked."
                : "Tier A baseline required: TierABaselineRequiredError until a passing Tier A baseline gate bundle exists.",
            systemImage: snapshot.tierABaselinePassed ? "checkmark.seal" : "lock.fill"
        )
        .font(.system(size: 10, weight: .semibold))
        .foregroundStyle(snapshot.tierABaselinePassed ? Color.secondary : Color.red)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("rsi.promotion.search.baseline-gate")
        .accessibilityLabel(
            Text("Tier A baseline gate. Tier A baseline must pass before search; otherwise TierABaselineRequiredError.")
        )
    }

    private var adapterCards: some View {
        VStack(alignment: .leading, spacing: 4) {
            ForEach(RSITierBCAdapterKind.allCases) { kind in
                VStack(alignment: .leading, spacing: 2) {
                    Text(kind.title)
                        .font(.system(size: 11, weight: .semibold))
                    Text(kind.promotionBoundary)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 2)
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("rsi.promotion.search.\(kind.rawValue)")
                .accessibilityLabel(Text("\(kind.title). \(kind.promotionBoundary)"))
            }
        }
    }

    private var boundsCard: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Explicit candidate/generation/time/compute caps")
                .font(.system(size: 12, weight: .semibold))
            Text("max_candidates=\(snapshot.maxCandidates) max_generations=\(snapshot.maxGenerations) max_wall_clock_ms=\(snapshot.maxWallClockMs) max_compute_units=\(snapshot.maxComputeUnits)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("Compatible parent lineage is verified before any bounded mutation is emitted.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.search.bounds")
    }

    private var hashCard: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Exact SHA-256 artifact/config/model/dataset/code verification")
                .font(.system(size: 12, weight: .semibold))
            Text("exact SHA-256 verification of artifact, weights, immutable base lineage, config, dataset and code")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
            Text("WeightArtifactManifest artifact_id=\(snapshot.artifactID)")
                .font(.system(size: 10, design: .monospaced))
            Text("artifact_hash=\(snapshot.artifactHash)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("weights_sha256=\(snapshot.weightsSHA256)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("base_weights_sha256=\(snapshot.baseWeightsSHA256)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("config_hash=\(snapshot.configHash)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("dataset_hash=\(snapshot.datasetHash)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text("code_hash=\(snapshot.codeHash)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.search.hashes")
        .accessibilityLabel(Text("Exact artifact hash \(snapshot.artifactHash), weights \(snapshot.weightsSHA256), immutable base \(snapshot.baseWeightsSHA256)."))
    }

    private var partialCheckpointCard: some View {
        Label(
            snapshot.partialCheckpointDetected
                ? "Partial/incomplete checkpoint detected: promoted candidate rejected and failed closed."
                : "Partial/incomplete checkpoint fails closed: missing weights.npz, manifest.json, artifact_manifest.json or staging markers are rejected with PartialCheckpointError.",
            systemImage: snapshot.partialCheckpointDetected ? "xmark.octagon" : "checkmark.shield"
        )
        .font(.system(size: 10, weight: .semibold))
        .foregroundStyle(snapshot.partialCheckpointDetected ? Color.red : Color.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("rsi.promotion.search.partial-checkpoint")
        .accessibilityLabel(Text("Partial or incomplete checkpoint fails closed."))
    }

    private var paretoSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Deterministic Pareto archive")
                .font(.system(size: 12, weight: .semibold))
            Text("objectives: primary_lift ↑ · cost_or_latency ↓ · anti_regression_margin ↑")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            ForEach(snapshot.paretoFront) { point in
                HStack(spacing: 6) {
                    Text(point.candidateID)
                        .font(.system(size: 10, weight: .semibold))
                    Spacer()
                    Text("primary_lift=\(String(format: "%.3f", point.primaryLift)) cost_or_latency=\(String(format: "%.3f", point.costOrLatency)) anti_regression_margin=\(String(format: "%.3f", point.antiRegressionMargin)) rank=\(point.paretoRank)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("rsi.promotion.search.pareto.\(point.candidateID)")
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.promotion.search.pareto")
        .accessibilityLabel(Text("Pareto archive frontier over primary_lift, cost_or_latency and anti_regression_margin."))
    }

    private var crossoverSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Bounded multi-parent crossover")
                .font(.system(size: 12, weight: .semibold))
            Text("parents=\(snapshot.crossoverParents.joined(separator: ", "))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Text(
                snapshot.crossoverConflict
                    ? snapshot.crossoverConflictMessage
                    : "Complementary diffs merged with no conflicts; locked surfaces and safety policies are never silently merged."
            )
            .font(.system(size: 10, weight: .semibold))
            .foregroundStyle(snapshot.crossoverConflict ? Color.orange : Color.secondary)
            .fixedSize(horizontal: false, vertical: true)
            Text("Overlapping or incompatible diffs raise CrossoverConflictError unless an explicit per-path resolution is supplied; locked safety surfaces and meta-config policy edits are never merged.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.promotion.search.crossover-conflict")
        .accessibilityLabel(
            Text("Multi-parent crossover conflict discipline. \(snapshot.crossoverConflictMessage) Locked safety surfaces are never silently merged.")
        )
    }
}
