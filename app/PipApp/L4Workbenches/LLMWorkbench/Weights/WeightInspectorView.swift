// Read-only weight inspector (M7·2): tensor shapes, layer norms, weight
// histograms and exact diffs between a read-only base checkpoint and clones.

import SwiftUI

public struct WeightsTensorStatsRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let shapeText: String
    public let dtype: String
    public let l2Norm: Double
    public let frobeniusNorm: Double
    public let spectralNorm: Double?
    public let maxAbs: Double
    public let sha256: String
    public let histogramCounts: [Int]

    public init(
        name: String,
        shapeText: String,
        dtype: String,
        l2Norm: Double,
        frobeniusNorm: Double,
        spectralNorm: Double? = nil,
        maxAbs: Double,
        sha256: String,
        histogramCounts: [Int] = []
    ) {
        self.id = name
        self.shapeText = shapeText
        self.dtype = dtype
        self.l2Norm = l2Norm
        self.frobeniusNorm = frobeniusNorm
        self.spectralNorm = spectralNorm
        self.maxAbs = maxAbs
        self.sha256 = sha256
        self.histogramCounts = histogramCounts
    }

    public var shortSHA: String { WeightsDisplay.prefix(sha256) }
    public var spectralLabel: String {
        guard let spectralNorm = spectralNorm else { return "n/a" }
        return "\(spectralNorm)"
    }
    public var histogramLabel: String {
        if histogramCounts.isEmpty { return "no histogram" }
        return histogramCounts.map { String($0) }.joined(separator: ",")
    }
}

public struct WeightsTensorDiffRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let exactEqual: Bool
    public let maxAbsDiff: Double?
    public let l2Difference: Double?
    public let relativeL2Difference: Double?
    public let changedFraction: Double?
    public let shapeMatch: Bool

    public init(
        name: String,
        exactEqual: Bool,
        maxAbsDiff: Double? = nil,
        l2Difference: Double? = nil,
        relativeL2Difference: Double? = nil,
        changedFraction: Double? = nil,
        shapeMatch: Bool = true
    ) {
        self.id = name
        self.exactEqual = exactEqual
        self.maxAbsDiff = maxAbsDiff
        self.l2Difference = l2Difference
        self.relativeL2Difference = relativeL2Difference
        self.changedFraction = changedFraction
        self.shapeMatch = shapeMatch
    }

    public var statusLabel: String {
        if !shapeMatch { return "shape mismatch (topology)" }
        return exactEqual ? "identical" : "changed"
    }
}

public struct WeightInspectorView: View {
    public let baseSHA256: String
    public let weightsSHA256: String
    public let tensorRows: [WeightsTensorStatsRow]
    public let diffRows: [WeightsTensorDiffRow]

    public init(
        baseSHA256: String,
        weightsSHA256: String,
        tensorRows: [WeightsTensorStatsRow] = [],
        diffRows: [WeightsTensorDiffRow] = []
    ) {
        self.baseSHA256 = baseSHA256
        self.weightsSHA256 = weightsSHA256
        self.tensorRows = tensorRows
        self.diffRows = diffRows
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Weight inspector")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                WeightsReadOnlyHashBadge(
                    hash: baseSHA256,
                    identifier: "weights.inspector.base-badge"
                )
            }
            Text("Read-only inspection of current \(WeightsDisplay.prefix(weightsSHA256))… tensors: shapes, Frobenius/L2/spectral norms, deterministic histograms and exact checkpoint diffs.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("weights.inspector.readonly-note")
            if tensorRows.isEmpty {
                Text("No tensors loaded yet. Choose a cloned checkpoint or the read-only base.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            ForEach(tensorRows) { row in
                VStack(alignment: .leading, spacing: 2) {
                    Text("\(row.id) · \(row.shapeText) · \(row.dtype)")
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                    Text("l2=\(row.l2Norm) frobenius=\(row.frobeniusNorm) spectral=\(row.spectralLabel) max_abs=\(row.maxAbs)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("sha256=\(row.shortSHA)… histogram=[\(row.histogramLabel)]")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("weights.inspector.tensor.\(row.id)")
                .accessibilityLabel(
                    Text("Tensor \(row.id), shape \(row.shapeText), L2 norm \(row.l2Norm), Frobenius norm \(row.frobeniusNorm), spectral norm \(row.spectralLabel).")
                )
            }
            Divider()
            Text("Exact tensor diff")
                .font(.system(size: 12, weight: .semibold))
            ForEach(diffRows) { row in
                HStack(spacing: 8) {
                    Text(row.id)
                        .font(.system(size: 11, design: .monospaced))
                    Text(row.statusLabel)
                        .font(.system(size: 10, weight: .semibold))
                    if let maxAbsDiff = row.maxAbsDiff {
                        Text("max_abs=\(maxAbsDiff)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    if let relativeL2Difference = row.relativeL2Difference {
                        Text("rel_l2=\(relativeL2Difference)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                }
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("weights.inspector.diff.\(row.id)")
                .accessibilityLabel(
                    Text("Tensor diff \(row.id): \(row.statusLabel).")
                )
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weights.inspector.root")
        .accessibilityLabel(
            Text("Weight inspector. \(L4Isolation.badge). Isolated read-only base \(WeightsDisplay.prefix(baseSHA256)).")
        )
        .accessibilityHint(
            Text("Inspect tensor norms, histograms and exact diffs without mutating weights.")
        )
    }
}
