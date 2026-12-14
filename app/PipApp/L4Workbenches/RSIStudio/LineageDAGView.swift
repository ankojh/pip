// Immutable content-addressed lineage DAG view (M9·1).
//
// Shows candidate node ids, parent edges, single-parent reflection patches,
// multi-parent crossover metadata, tier, exact diff/code/config/model/dataset
// hashes, gate verdict/status, metrics and deterministic Pareto archive ranks.
// M9·2 owns actual promoted/rolled_back pointer execution; this view is read-only
// isolated inspection.

import SwiftUI

public enum RSILineageMutationKind: String, CaseIterable, Sendable {
    case baseline
    case reflectionPatch = "reflection_patch"
    case populationMutation = "population_mutation"
    case crossover

    public var label: String {
        switch self {
        case .baseline: return "Baseline"
        case .reflectionPatch: return "Targeted reflection patch (single parent)"
        case .populationMutation: return "Population mutation"
        case .crossover: return "Multi-parent crossover metadata"
        }
    }
}

public enum RSILineageNodeStatus: String, CaseIterable, Sendable {
    case candidate
    case pruned
    case gatedPass = "gated_pass"
    case promoted
    case rolledBack = "rolled_back"
}

public struct RSILineageNodeSnapshot: Identifiable, Equatable, Sendable {
    public let id: String
    public let candidateID: String
    public let parentIDs: [String]
    public let mutationKind: RSILineageMutationKind
    public let tierLabel: String
    public let diffSHA256: String
    public let codeSHA256: String
    public let configSHA256: String
    public let modelSHA256: String
    public let datasetSHA256: String
    public let gateVerdict: String
    public let status: RSILineageNodeStatus
    public let paretoRank: Int?
    public let metrics: [String: Double]

    public init(
        id: String,
        candidateID: String,
        parentIDs: [String],
        mutationKind: RSILineageMutationKind,
        tierLabel: String,
        diffSHA256: String,
        codeSHA256: String,
        configSHA256: String,
        modelSHA256: String,
        datasetSHA256: String,
        gateVerdict: String,
        status: RSILineageNodeStatus,
        paretoRank: Int?,
        metrics: [String: Double]
    ) {
        self.id = id
        self.candidateID = candidateID
        self.parentIDs = parentIDs
        self.mutationKind = mutationKind
        self.tierLabel = tierLabel
        self.diffSHA256 = diffSHA256
        self.codeSHA256 = codeSHA256
        self.configSHA256 = configSHA256
        self.modelSHA256 = modelSHA256
        self.datasetSHA256 = datasetSHA256
        self.gateVerdict = gateVerdict
        self.status = status
        self.paretoRank = paretoRank
        self.metrics = metrics
    }

    public var contentAddressLabel: String {
        RSIStudioDisplay.prefix(id, length: 16)
    }
}

public struct RSILineageDAGSnapshot: Equatable, Sendable {
    public let nodes: [RSILineageNodeSnapshot]
    public let paretoObjectives: [String]
    public let paretoFrontNodeIDs: [String]
    public let archiveSHA256: String
    public let baselineCandidateID: String
    public let singleParentReflectionsSupported: Bool
    public let multiParentCrossoverSupported: Bool
    public let promotedPointerExecutionOwner: String
    public let rollbackExecutionOwner: String

    public init(
        nodes: [RSILineageNodeSnapshot],
        paretoObjectives: [String],
        paretoFrontNodeIDs: [String],
        archiveSHA256: String,
        baselineCandidateID: String = "baseline",
        singleParentReflectionsSupported: Bool = true,
        multiParentCrossoverSupported: Bool = true,
        promotedPointerExecutionOwner: String = "M9·2",
        rollbackExecutionOwner: String = "M9·2"
    ) {
        self.nodes = nodes
        self.paretoObjectives = paretoObjectives
        self.paretoFrontNodeIDs = paretoFrontNodeIDs
        self.archiveSHA256 = archiveSHA256
        self.baselineCandidateID = baselineCandidateID
        self.singleParentReflectionsSupported = singleParentReflectionsSupported
        self.multiParentCrossoverSupported = multiParentCrossoverSupported
        self.promotedPointerExecutionOwner = promotedPointerExecutionOwner
        self.rollbackExecutionOwner = rollbackExecutionOwner
    }

    public static func sample() -> RSILineageDAGSnapshot {
        let baseline = RSILineageNodeSnapshot(
            id: "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
            candidateID: "baseline",
            parentIDs: [],
            mutationKind: .baseline,
            tierLabel: "Tier A",
            diffSHA256: "0000000000000000000000000000000000000000000000000000000000000000",
            codeSHA256: "4444444444444444444444444444444444444444444444444444444444444444",
            configSHA256: "5555555555555555555555555555555555555555555555555555555555555555",
            modelSHA256: "6666666666666666666666666666666666666666666666666666666666666666",
            datasetSHA256: "7777777777777777777777777777777777777777777777777777777777777777",
            gateVerdict: "baseline",
            status: .candidate,
            paretoRank: 1,
            metrics: ["verified_completion": 0.5, "step_latency": 100.0]
        )
        let candidate = RSILineageNodeSnapshot(
            id: "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee",
            candidateID: "rsi-lesson-prompt-candidate-v1",
            parentIDs: [baseline.id],
            mutationKind: .reflectionPatch,
            tierLabel: "Tier A · prompts",
            diffSHA256: "3333333333333333333333333333333333333333333333333333333333333333",
            codeSHA256: "4444444444444444444444444444444444444444444444444444444444444444",
            configSHA256: "5555555555555555555555555555555555555555555555555555555555555555",
            modelSHA256: "6666666666666666666666666666666666666666666666666666666666666666",
            datasetSHA256: "7777777777777777777777777777777777777777777777777777777777777777",
            gateVerdict: "reject",
            status: .pruned,
            paretoRank: 0,
            metrics: ["verified_completion": 1.0, "step_latency": 100.0]
        )
        return RSILineageDAGSnapshot(
            nodes: [baseline, candidate],
            paretoObjectives: ["verified_completion", "step_latency"],
            paretoFrontNodeIDs: [candidate.id, baseline.id],
            archiveSHA256: "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
        )
    }
}

public struct LineageDAGView: View {
    public let snapshot: RSILineageDAGSnapshot

    public init(snapshot: RSILineageDAGSnapshot = .sample()) {
        self.snapshot = snapshot
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                paretoPanel
                nodeList
                RSIWorkbenchBoundaryNotice(
                    message: "Lineage DAG is immutable and content-addressed. Single-parent reflection patches and multi-parent crossover metadata are recorded deterministically; promoted/rolled_back pointer transitions and one-click live rollback are M9·2-owned and executed only by M9·2.",
                    identifier: "rsi.lineage.m9-2-boundary"
                )
            }
            .padding(10)
        }
        .focusable(true)
        .textSelection(.enabled)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("rsi.lineage.root")
        .accessibilityLabel(
            Text("Isolated predict-only immutable content-addressed RSI lineage DAG. \(L4Isolation.badge). Nodes, parent edges, Pareto ranks and gate verdicts.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Immutable lineage DAG")
                .font(.system(size: 13, weight: .semibold))
            Text("\(snapshot.nodes.count) nodes")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
            Spacer()
            Text("crossover=\(snapshot.multiParentCrossoverSupported ? "metadata" : "off") · baseline=\(snapshot.baselineCandidateID)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
    }

    private var paretoPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Pareto archive metadata")
                .font(.system(size: 11, weight: .semibold))
            Text("objectives: \(snapshot.paretoObjectives.joined(separator: ", ")) · front: \(snapshot.paretoFrontNodeIDs.map { RSIStudioDisplay.prefix($0, length: 8) }.joined(separator: ", "))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("archive \(RSIStudioDisplay.prefix(snapshot.archiveSHA256)) · single-parent reflection supported=\(snapshot.singleParentReflectionsSupported ? "true" : "false") · multi-parent crossover supported=\(snapshot.multiParentCrossoverSupported ? "true" : "false")")
                .font(.system(size: 9, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("rsi.lineage.pareto")
        .accessibilityLabel(Text("Deterministic Pareto archive metadata over immutable lineage nodes."))
    }

    private var nodeList: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(snapshot.nodes) { node in
                VStack(alignment: .leading, spacing: 3) {
                    HStack(spacing: 6) {
                        Text(node.candidateID)
                            .font(.system(size: 11, weight: .semibold))
                        Text(node.mutationKind.label)
                            .font(.system(size: 9, weight: .medium))
                            .foregroundStyle(.secondary)
                        Text(node.status.rawValue)
                            .font(.system(size: 9, weight: .semibold))
                            .padding(.horizontal, 6)
                            .padding(.vertical, 1)
                            .background(Capsule().fill(Color.secondary.opacity(0.14)))
                        Spacer()
                        Text("rank \(node.paretoRank.map(String.init) ?? "—")")
                            .font(.system(size: 9, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Text("node \(node.contentAddressLabel) · parents \(node.parentIDs.isEmpty ? "root" : node.parentIDs.map { RSIStudioDisplay.prefix($0, length: 8) }.joined(separator: ", "))")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("\(node.tierLabel) · diff \(RSIStudioDisplay.prefix(node.diffSHA256, length: 8)) · code \(RSIStudioDisplay.prefix(node.codeSHA256, length: 8)) · config \(RSIStudioDisplay.prefix(node.configSHA256, length: 8)) · model \(RSIStudioDisplay.prefix(node.modelSHA256, length: 8)) · dataset \(RSIStudioDisplay.prefix(node.datasetSHA256, length: 8))")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    Text("gate=\(node.gateVerdict) · metrics: \(node.metrics.keys.sorted().map { "\($0)=\(node.metrics[$0] ?? 0)" }.joined(separator: ", "))")
                        .font(.system(size: 9, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.06)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("rsi.lineage.node.\(node.candidateID)")
                .accessibilityLabel(Text("Lineage node \(node.candidateID), \(node.mutationKind.label), status \(node.status.rawValue), gate verdict \(node.gateVerdict), Pareto rank \(node.paretoRank.map(String.init) ?? "none")."))
            }
        }
    }
}
