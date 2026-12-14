// Model merging and task arithmetic panel (M7·2): deterministic linear, SLERP,
// TIES, DARE and task-vector add/subtract over compatible cloned checkpoints,
// with preflight storage/memory summary, explicit compatibility checklist and
// accurate endpoint assumptions per algorithm.

import SwiftUI

public enum WeightsMergeAlgorithm: String, CaseIterable, Identifiable, Sendable {
    case linear
    case slerp
    case ties
    case dare
    case taskVectorAdd = "task_vector_add"
    case taskVectorSubtract = "task_vector_subtract"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .linear: return "Linear interpolation"
        case .slerp: return "SLERP"
        case .ties: return "TIES-Merging"
        case .dare: return "DARE"
        case .taskVectorAdd: return "Task-vector add"
        case .taskVectorSubtract: return "Task-vector subtract"
        }
    }

    public var revision: String {
        switch self {
        case .linear: return "linear-interpolation-v1"
        case .slerp: return "tensor-slerp-v1"
        case .ties: return "yadav2023-ties-per-tensor-v1"
        case .dare: return "yu2024-dare-bernoulli-rescale-v1"
        case .taskVectorAdd, .taskVectorSubtract:
            return "ilharco2023-task-vector-v1"
        }
    }

    public var requiresSeed: Bool { self == .dare }
    public var requiresDensity: Bool { self == .ties }
    public var requiresDropRate: Bool { self == .dare }
    public var usesInterpolationEndpoints: Bool { self == .linear || self == .slerp }

    /// Explicit per-algorithm endpoint semantics; interpolation endpoints do not generalize.
    public var endpointNote: String {
        if usesInterpolationEndpoints {
            return "Endpoints are exact: alpha=0 -> A, alpha=1 -> B."
        }
        return "Interpolation endpoint assumptions (alpha=0 -> A, alpha=1 -> B) do not apply to \(title)."
    }

    public var accessibilityIdentifier: String {
        "weights.merge.algorithm.\(rawValue)"
    }
}

public struct WeightsMergeCompatibilityRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let label: String
    public let passed: Bool
    public let detail: String

    public init(id: String, label: String, passed: Bool, detail: String) {
        self.id = id
        self.label = label
        self.passed = passed
        self.detail = detail
    }
}

public struct ModelMergeView: View {
    public let baseSHA256: String
    public let compatibilityRows: [WeightsMergeCompatibilityRow]
    public let preflight: WeightsPreflightSummary
    public let onMerge: (WeightsMergeAlgorithm, Double, Double, Double, Int) -> Void
    @State private var algorithm: WeightsMergeAlgorithm
    @State private var alpha: Double
    @State private var density: Double
    @State private var dropRate: Double
    @State private var seed: Int

    public init(
        baseSHA256: String,
        compatibilityRows: [WeightsMergeCompatibilityRow] = [],
        preflight: WeightsPreflightSummary = WeightsPreflightSummary(),
        initialAlgorithm: WeightsMergeAlgorithm = .linear,
        onMerge: @escaping (WeightsMergeAlgorithm, Double, Double, Double, Int) -> Void = { _, _, _, _, _ in }
    ) {
        self.baseSHA256 = baseSHA256
        self.compatibilityRows = compatibilityRows
        self.preflight = preflight
        self.onMerge = onMerge
        _algorithm = State(initialValue: initialAlgorithm)
        _alpha = State(initialValue: 0.5)
        _density = State(initialValue: 0.2)
        _dropRate = State(initialValue: 0.5)
        _seed = State(initialValue: 0)
    }

    private var compatibilityPassed: Bool {
        compatibilityRows.allSatisfy { $0.passed }
    }

    private var canMerge: Bool {
        compatibilityPassed && alpha.isFinite && density.isFinite && dropRate.isFinite && seed >= 0
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Model merge & task arithmetic")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                WeightsReadOnlyHashBadge(
                    hash: baseSHA256,
                    identifier: "weights.merge.base-badge"
                )
            }
            Text("Outputs are cloned merged checkpoints with pinned lineage and algorithm revisions. Common base lineage, tensor keys/shapes, tokenizer/architecture, scaling and precision are validated before allocation; cancellation cleans partial staging outputs atomically.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("weights.merge.compatibility-note")
            Picker("Merge algorithm", selection: $algorithm) {
                ForEach(WeightsMergeAlgorithm.allCases) { item in
                    Text(item.title).tag(item)
                }
            }
            .accessibilityIdentifier("weights.merge.algorithm-picker")
            .accessibilityLabel(Text("Merge algorithm"))
            Text("revision: \(algorithm.revision)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("weights.merge.revision")
            Text(algorithm.endpointNote)
                .font(.system(size: 11, weight: .medium))
                .accessibilityIdentifier("weights.merge.endpoint-note")
                .accessibilityLabel(Text(algorithm.endpointNote))
            HStack(spacing: 8) {
                TextField("Alpha", value: $alpha, format: .number)
                    .frame(width: 72)
                    .accessibilityIdentifier("weights.merge.alpha")
                    .accessibilityLabel(Text("Interpolation alpha between 0 and 1"))
                if algorithm.requiresDensity {
                    TextField("Density", value: $density, format: .number)
                        .frame(width: 72)
                        .accessibilityIdentifier("weights.merge.density")
                        .accessibilityLabel(Text("TIES density"))
                }
                if algorithm.requiresDropRate {
                    TextField("Drop rate", value: $dropRate, format: .number)
                        .frame(width: 72)
                        .accessibilityIdentifier("weights.merge.drop-rate")
                        .accessibilityLabel(Text("DARE drop rate"))
                    TextField("Seed", value: $seed, format: .number)
                        .frame(width: 72)
                        .accessibilityIdentifier("weights.merge.seed")
                        .accessibilityLabel(Text("DARE Bernoulli seed"))
                }
            }
            WeightsPreflightSummaryView(summary: preflight)
            VStack(alignment: .leading, spacing: 3) {
                Text("Pre-merge compatibility")
                    .font(.system(size: 12, weight: .semibold))
                if compatibilityRows.isEmpty {
                    Text("No merge inputs selected yet.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                ForEach(compatibilityRows) { row in
                    HStack(spacing: 6) {
                        Image(systemName: row.passed ? "checkmark.circle.fill" : "xmark.octagon.fill")
                            .accessibilityHidden(true)
                        Text("\(row.label): \(row.detail)")
                            .font(.system(size: 10))
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("weights.merge.compat.\(row.id)")
                    .accessibilityLabel(
                        Text("Compatibility \(row.label): \(row.passed ? "passed" : "blocked"), \(row.detail)")
                    )
                }
            }
            HStack(spacing: 10) {
                Button("Merge into clone") {
                    onMerge(algorithm, alpha, density, dropRate, seed)
                }
                .disabled(!canMerge)
                .keyboardShortcut(.return, modifiers: [.command])
                .accessibilityIdentifier("weights.merge.apply")
                .accessibilityLabel(Text("Run merge into a cloned checkpoint"))
                Text(compatibilityPassed ? "Compatibility ready" : "Merge blocked by compatibility checks")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("weights.merge.status")
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weights.merge.root")
        .accessibilityLabel(
            Text("Model merge view. \(L4Isolation.badge). Isolated cloned merge with read-only base \(WeightsDisplay.prefix(baseSHA256)).")
        )
        .accessibilityHint(
            Text("Validate compatibility, choose a deterministic merge algorithm and write a cloned merged checkpoint.")
        )
    }
}
