// LoRA adapter lifecycle panel (M7·2): attach, hot-swap, stack, scale
// (alpha/r or explicit multiplier), detach and bake into a cloned checkpoint,
// with mandatory ModelSession KV/prefix cache invalidation visibility.

import SwiftUI

public struct WeightsAdapterRow: Identifiable, Equatable, Sendable {
    public let id: String
    public let rank: Int
    public let alpha: Double
    public let multiplier: Double
    public let effectiveScale: Double
    public let active: Bool
    public let digest: String
    public let targetModules: [String]

    public init(
        adapterID: String,
        rank: Int,
        alpha: Double,
        multiplier: Double = 1.0,
        active: Bool = true,
        digest: String = "",
        targetModules: [String] = []
    ) {
        self.id = adapterID
        self.rank = rank
        self.alpha = alpha
        self.multiplier = multiplier
        self.effectiveScale = (alpha / Double(max(rank, 1))) * multiplier
        self.active = active
        self.digest = digest
        self.targetModules = targetModules
    }

    public var alphaOverRank: Double { alpha / Double(max(rank, 1)) }
    public var scaleLabel: String {
        "alpha/r=\(alphaOverRank) multiplier=\(multiplier) effective=\(effectiveScale)"
    }
    public var shortDigest: String { WeightsDisplay.prefix(digest) }
    public var stackSummary: String { targetModules.joined(separator: ", ") }
}

public struct WeightsAdapterBaselineDiff: Equatable, Sendable {
    public let generation: Int
    public let activeAdapterIDs: [String]
    public let baseWeightsUnchanged: Bool
    public let parameterDeltaL2: Double
    public let logitsMaxAbsDiff: Double
    public let targetTokenChanged: Bool

    public init(
        generation: Int = 0,
        activeAdapterIDs: [String] = [],
        baseWeightsUnchanged: Bool = true,
        parameterDeltaL2: Double = 0,
        logitsMaxAbsDiff: Double = 0,
        targetTokenChanged: Bool = false
    ) {
        self.generation = generation
        self.activeAdapterIDs = activeAdapterIDs
        self.baseWeightsUnchanged = baseWeightsUnchanged
        self.parameterDeltaL2 = parameterDeltaL2
        self.logitsMaxAbsDiff = logitsMaxAbsDiff
        self.targetTokenChanged = targetTokenChanged
    }

    public var activeSummary: String {
        activeAdapterIDs.isEmpty ? "baseline (no adapters)" : activeAdapterIDs.joined(separator: " + ")
    }
}

public struct LoRAAdapterManagerView: View {
    public let baseSHA256: String
    public let adapters: [WeightsAdapterRow]
    public let baselineDiff: WeightsAdapterBaselineDiff
    public let onAttach: () -> Void
    public let onHotSwap: (String) -> Void
    public let onStack: ([String]) -> Void
    public let onScale: (String, Double) -> Void
    public let onDetach: (String) -> Void
    public let onBake: () -> Void

    public init(
        baseSHA256: String,
        adapters: [WeightsAdapterRow] = [],
        baselineDiff: WeightsAdapterBaselineDiff = WeightsAdapterBaselineDiff(),
        onAttach: @escaping () -> Void = {},
        onHotSwap: @escaping (String) -> Void = { _ in },
        onStack: @escaping ([String]) -> Void = { _ in },
        onScale: @escaping (String, Double) -> Void = { _, _ in },
        onDetach: @escaping (String) -> Void = { _ in },
        onBake: @escaping () -> Void = {}
    ) {
        self.baseSHA256 = baseSHA256
        self.adapters = adapters
        self.baselineDiff = baselineDiff
        self.onAttach = onAttach
        self.onHotSwap = onHotSwap
        self.onStack = onStack
        self.onScale = onScale
        self.onDetach = onDetach
        self.onBake = onBake
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("LoRA adapters")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                WeightsReadOnlyHashBadge(
                    hash: baseSHA256,
                    identifier: "weights.adapters.base-badge"
                )
            }
            Text("Hot-swap, stack and scale adapters with effective scale alpha/r * multiplier. Every attach, swap, scale, detach or reset invalidates dependent ModelSession KV/prefix caches; stale cache reuse fails closed.")
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("weights.adapters.cache-invalidation-note")
            HStack(spacing: 8) {
                Button("Attach adapter") { onAttach() }
                    .accessibilityIdentifier("weights.adapters.attach")
                    .accessibilityLabel(Text("Attach a LoRA adapter to the cloned workspace"))
                Button("Bake active stack") { onBake() }
                    .disabled(adapters.filter { $0.active }.isEmpty)
                    .keyboardShortcut(.return, modifiers: [.command, .shift])
                    .accessibilityIdentifier("weights.adapters.bake")
                    .accessibilityLabel(
                        Text("Bake active adapters into a cloned checkpoint without mutating base weights")
                    )
                Button("Stack all active") {
                    onStack(adapters.filter { $0.active }.map { $0.id })
                }
                .accessibilityIdentifier("weights.adapters.stack")
                .accessibilityLabel(Text("Set the active adapter stack order"))
            }
            if adapters.isEmpty {
                Text("No LoRA adapters attached. Base weights stay read-only.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            ForEach(adapters) { adapter in
                VStack(alignment: .leading, spacing: 2) {
                    HStack(spacing: 8) {
                        Text("\(adapter.id) · rank \(adapter.rank) · \(adapter.active ? "active" : "inactive")")
                            .font(.system(size: 11, weight: .medium))
                        Spacer()
                        Button("Hot-swap") { onHotSwap(adapter.id) }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("weights.adapters.hot-swap.\(adapter.id)")
                            .accessibilityLabel(Text("Hot-swap adapter \(adapter.id)"))
                        Button("Scale x2") { onScale(adapter.id, 2.0) }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("weights.adapters.scale.\(adapter.id)")
                            .accessibilityLabel(Text("Double adapter \(adapter.id) multiplier"))
                        Button("Detach") { onDetach(adapter.id) }
                            .buttonStyle(.plain)
                            .accessibilityIdentifier("weights.adapters.detach.\(adapter.id)")
                            .accessibilityLabel(Text("Detach adapter \(adapter.id)"))
                    }
                    Text(adapter.scaleLabel)
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Text("digest \(adapter.shortDigest)… targets \(adapter.stackSummary)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("weights.adapters.row.\(adapter.id)")
                .accessibilityLabel(
                    Text("LoRA adapter \(adapter.id), rank \(adapter.rank), \(adapter.scaleLabel).")
                )
            }
            Divider()
            VStack(alignment: .leading, spacing: 3) {
                Text("Instant baseline diff")
                    .font(.system(size: 12, weight: .semibold))
                Text("active: \(baselineDiff.activeSummary) · generation \(baselineDiff.generation)")
                    .font(.system(size: 10, design: .monospaced))
                Text("base_unchanged=\(baselineDiff.baseWeightsUnchanged) parameter_delta_l2=\(baselineDiff.parameterDeltaL2) logits_max_abs=\(baselineDiff.logitsMaxAbsDiff) target_token_changed=\(baselineDiff.targetTokenChanged)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .accessibilityElement(children: .combine)
            .accessibilityIdentifier("weights.adapters.baseline-diff")
            .accessibilityLabel(
                Text("Baseline diff: \(baselineDiff.activeSummary), base unchanged \(baselineDiff.baseWeightsUnchanged), logits maximum difference \(baselineDiff.logitsMaxAbsDiff).")
            )
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("weights.adapters.root")
        .accessibilityLabel(
            Text("LoRA adapter manager. \(L4Isolation.badge). Isolated workspace; base weights \(WeightsDisplay.prefix(baseSHA256)) stay read-only.")
        )
        .accessibilityHint(
            Text("Attach, hot-swap, stack, scale, detach or bake LoRA adapters on cloned checkpoints.")
        )
    }
}
