// Cloned-copy surgical weight edit panel (M7·2): low-rank SVD truncation,
// rank-1/low-rank edits and targeted slice scaling/zeroing. Shape-changing
// topology edits stay out of scope and point to the M7·4 architecture sandbox.

import SwiftUI

public enum WeightsSurgicalEditKind: String, CaseIterable, Identifiable, Sendable {
    case svdTruncation = "svd_truncation"
    case lowRank = "low_rank"
    case rank1 = "rank1"
    case sliceScale = "slice_scale"
    case sliceZero = "slice_zero"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .svdTruncation: return "SVD truncation"
        case .lowRank: return "Low-rank edit"
        case .rank1: return "Rank-1 edit"
        case .sliceScale: return "Slice scale"
        case .sliceZero: return "Slice zero"
        }
    }

    public var equation: String {
        switch self {
        case .svdTruncation: return "W' = U[:, :r] diag(S[:r]) Vt[:r, :]"
        case .lowRank: return "W' = W + alpha * U V^T"
        case .rank1: return "W' = W + alpha * u v^T"
        case .sliceScale: return "W[slice] = factor * W[slice]"
        case .sliceZero: return "W[slice] = 0"
        }
    }

    public var requiresRank: Bool {
        self == .svdTruncation || self == .lowRank || self == .rank1
    }

    public var requiresSlice: Bool {
        self == .sliceScale || self == .sliceZero
    }

    public var accessibilityIdentifier: String {
        "weights.surgical.kind.\(rawValue)"
    }
}

public struct WeightsSurgicalEditDraft: Equatable, Sendable {
    public var tensorName: String
    public var editKind: WeightsSurgicalEditKind
    public var rank: Int
    public var alpha: Double
    public var axis: Int
    public var sliceStart: Int
    public var sliceStop: Int
    public var sliceFactor: Double

    public init(
        tensorName: String = "blocks.0.attn.w_q",
        editKind: WeightsSurgicalEditKind = .rank1,
        rank: Int = 1,
        alpha: Double = 1.0,
        axis: Int = 0,
        sliceStart: Int = 0,
        sliceStop: Int = 1,
        sliceFactor: Double = 1.0
    ) {
        self.tensorName = tensorName
        self.editKind = editKind
        self.rank = rank
        self.alpha = alpha
        self.axis = axis
        self.sliceStart = sliceStart
        self.sliceStop = sliceStop
        self.sliceFactor = sliceFactor
    }

    public var blockingReasons: [String] {
        var reasons: [String] = []
        if tensorName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            reasons.append("Select a parameter tensor name.")
        }
        if editKind.requiresRank && rank < 1 {
            reasons.append("Rank must be at least 1.")
        }
        if editKind.requiresSlice {
            if sliceStart < 0 || sliceStop <= sliceStart {
                reasons.append("Slice range must satisfy 0 <= start < stop.")
            }
            if !sliceFactor.isFinite {
                reasons.append("Slice factor must be finite.")
            }
        }
        if !alpha.isFinite {
            reasons.append("Alpha must be finite.")
        }
        return reasons
    }

    public var canApply: Bool { blockingReasons.isEmpty }

    public var summary: String {
        switch editKind {
        case .svdTruncation:
            return "\(tensorName) rank=\(rank) (cloned copy)"
        case .lowRank, .rank1:
            return "\(tensorName) alpha=\(alpha) rank=\(rank) (cloned copy)"
        case .sliceScale:
            return "\(tensorName) axis=\(axis) [\(sliceStart):\(sliceStop)] factor=\(sliceFactor)"
        case .sliceZero:
            return "\(tensorName) axis=\(axis) [\(sliceStart):\(sliceStop)] zero"
        }
    }
}

public struct SurgicalEditView: View {
    public let baseSHA256: String
    public let onApply: (WeightsSurgicalEditDraft) -> Void
    public let onDiscardAndReset: () -> Void
    @State private var draft: WeightsSurgicalEditDraft

    public init(
        baseSHA256: String,
        initialDraft: WeightsSurgicalEditDraft = WeightsSurgicalEditDraft(),
        onApply: @escaping (WeightsSurgicalEditDraft) -> Void = { _ in },
        onDiscardAndReset: @escaping () -> Void = {}
    ) {
        self.baseSHA256 = baseSHA256
        self.onApply = onApply
        self.onDiscardAndReset = onDiscardAndReset
        _draft = State(initialValue: initialDraft)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Surgical edit")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                WeightsReadOnlyHashBadge(
                    hash: baseSHA256,
                    identifier: "weights.surgical.base-badge"
                )
            }
            Text("Edits apply only to a cloned checkpoint. The read-only base weights are hash-verified before and after every operation; discarding the clone restores forward-pass parity.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("weights.surgical.clone-only-note")
            Text("Shape-changing or topology-mutating edits are rejected here; architecture sandbox experiments belong to M7·4.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("weights.surgical.topology-notice")
            Picker("Edit kind", selection: $draft.editKind) {
                ForEach(WeightsSurgicalEditKind.allCases) { kind in
                    Text(kind.title).tag(kind)
                }
            }
            .accessibilityIdentifier("weights.surgical.kind-picker")
            .accessibilityLabel(Text("Surgical edit kind"))
            Text(draft.editKind.equation)
                .font(.system(size: 11, design: .monospaced))
                .accessibilityIdentifier("weights.surgical.equation")
            HStack(spacing: 8) {
                TextField("Tensor", text: $draft.tensorName)
                    .textFieldStyle(.roundedBorder)
                    .accessibilityIdentifier("weights.surgical.tensor")
                    .accessibilityLabel(Text("Target tensor name"))
                if draft.editKind.requiresRank {
                    TextField("Rank", value: $draft.rank, format: .number)
                        .frame(width: 56)
                        .accessibilityIdentifier("weights.surgical.rank")
                        .accessibilityLabel(Text("Rank"))
                    TextField("Alpha", value: $draft.alpha, format: .number)
                        .frame(width: 76)
                        .accessibilityIdentifier("weights.surgical.alpha")
                        .accessibilityLabel(Text("Alpha"))
                }
            }
            if draft.editKind.requiresSlice {
                HStack(spacing: 8) {
                    TextField("Axis", value: $draft.axis, format: .number)
                        .frame(width: 56)
                    TextField("Start", value: $draft.sliceStart, format: .number)
                        .frame(width: 64)
                    TextField("Stop", value: $draft.sliceStop, format: .number)
                        .frame(width: 64)
                    if draft.editKind == .sliceScale {
                        TextField("Factor", value: $draft.sliceFactor, format: .number)
                            .frame(width: 76)
                    }
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("weights.surgical.slice-fields")
                .accessibilityLabel(Text("Targeted slice axis, start, stop and factor"))
            }
            if !draft.blockingReasons.isEmpty {
                Text(draft.blockingReasons.joined(separator: " "))
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("weights.surgical.blocking")
            }
            HStack(spacing: 10) {
                Button("Apply to clone") {
                    onApply(draft)
                }
                .disabled(!draft.canApply)
                .keyboardShortcut(.return, modifiers: [.command])
                .accessibilityIdentifier("weights.surgical.apply")
                .accessibilityLabel(Text("Apply surgical edit to a cloned checkpoint"))
                Button("Discard clone and reset") {
                    onDiscardAndReset()
                }
                .accessibilityIdentifier("weights.surgical.discard-reset")
                .accessibilityLabel(
                    Text("Discard cloned artifact and verify restored base forward parity")
                )
            }
            Text("Pending: \(draft.summary)")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("weights.surgical.summary")
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weights.surgical.root")
        .accessibilityLabel(
            Text("Surgical weight edit. \(L4Isolation.badge). Isolated cloned copies only with immutable base \(WeightsDisplay.prefix(baseSHA256)).")
        )
        .accessibilityHint(
            Text("Choose a shape-preserving surgical edit and apply it to a disposable clone.")
        )
    }
}
