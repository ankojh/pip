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

    // P2·2 live wiring: the shared store comes from `PipChatStore` inside the
    // chat window; the separate L4 window and previews fall back to their own.
    @Environment(\.pipLabsTransport) private var labsTransport
    @Environment(\.pipAdapterStore) private var sharedAdapterStore
    @Environment(\.pipOnAdapterChanged) private var onAdapterChanged
    @StateObject private var ownAdapterStore: PipAdapterStore

    public init(
        baseSHA256: String,
        adapters: [WeightsAdapterRow] = [],
        baselineDiff: WeightsAdapterBaselineDiff = WeightsAdapterBaselineDiff(),
        onAttach: @escaping () -> Void = {},
        onHotSwap: @escaping (String) -> Void = { _ in },
        onStack: @escaping ([String]) -> Void = { _ in },
        onScale: @escaping (String, Double) -> Void = { _, _ in },
        onDetach: @escaping (String) -> Void = { _ in },
        onBake: @escaping () -> Void = {},
        adapterStore: PipAdapterStore? = nil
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
        _ownAdapterStore = StateObject(wrappedValue: adapterStore ?? PipAdapterStore())
    }

    /// The store that drives the live panel, or nil when only the M7·2 sample
    /// reference stack is available (no daemon transport attached).
    private var liveStore: PipAdapterStore? {
        if let sharedAdapterStore { return sharedAdapterStore }
        return (labsTransport != nil || ownAdapterStore.isConnected) ? ownAdapterStore : nil
    }

    private var transportIdentity: ObjectIdentifier? {
        labsTransport.map { ObjectIdentifier($0) }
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
            if let liveStore {
                LiveAdapterPanel(store: liveStore)
            } else {
                sampleReference
            }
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
        .task(id: transportIdentity) {
            guard sharedAdapterStore == nil else { return }
            ownAdapterStore.attachTransport(labsTransport, onAdapterChanged: onAdapterChanged)
        }
    }

    /// Offline M7·2 reference stack (sample rows, no daemon attached).
    @ViewBuilder
    private var sampleReference: some View {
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
}

// MARK: - P2·2 live adapter manager (real /v1/labs/adapters/*)

extension LoRAAdapterManagerView {
    struct LiveAdapterPanel: View {
        @ObservedObject var store: PipAdapterStore
        @State private var pendingFuseId: String?
        @State private var pendingDeleteId: String?

        var body: some View {
            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 8) {
                    Text(store.provenanceLabel)
                        .font(.system(size: 10, weight: .semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.accentColor.opacity(store.isConnected ? 0.16 : 0.06)))
                        .accessibilityIdentifier("weights.adapters.live.provenance")
                        .accessibilityLabel(Text("Runtime provenance \(store.provenanceLabel)"))
                    Text("Hot-swap attaches onto the already-loaded Local MLX base without reloading weights from disk; scale 0.0 contributes nothing (identical to Base). No KV/prefix cache is kept across MLX chat turns, so the next turn always uses the current adapter and scale.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("weights.adapters.live.note")
                    Spacer()
                    Button {
                        Task { await store.refresh() }
                    } label: {
                        Image(systemName: "arrow.clockwise")
                    }
                    .buttonStyle(.plain)
                    .help("Refresh adapters")
                    .accessibilityIdentifier("weights.adapters.live.refresh")
                    .accessibilityLabel(Text("Refresh LoRA adapters"))
                }
                messages
                activeSection
                Divider()
                Text("Trained adapters (\(store.adapters.count))")
                    .font(.system(size: 12, weight: .semibold))
                if store.adapters.isEmpty {
                    Text("No trained adapters yet. Train one in LLM → Training Lab.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                ForEach(store.adapters) { adapter in
                    adapterRow(adapter)
                }
                if let fused = store.lastFuseResult {
                    Divider()
                    VStack(alignment: .leading, spacing: 2) {
                        Text("Fused checkpoint \(fused.fusedModelId)")
                            .font(.system(size: 11, weight: .medium))
                        Text("\(fused.fusedModelPath) · scale \(fused.scale) · \(fused.fusedLayers) layer(s) · base untouched \(fused.baseWeightsVerifiedUntouched ? "verified" : "unverified")")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(2)
                            .truncationMode(.middle)
                    }
                    .accessibilityElement(children: .combine)
                    .accessibilityIdentifier("weights.adapters.live.fuse-result")
                }
            }
            .task {
                await store.refresh()
            }
            .confirmationDialog(
                "Fuse adapter into a new cloned checkpoint?",
                isPresented: Binding(
                    get: { pendingFuseId != nil },
                    set: { if !$0 { pendingFuseId = nil } }
                ),
                titleVisibility: .visible
            ) {
                Button("Fuse to Cloned Model") {
                    if let id = pendingFuseId {
                        Task { await store.fuse(adapterId: id) }
                    }
                    pendingFuseId = nil
                }
                Button("Cancel", role: .cancel) { pendingFuseId = nil }
            } message: {
                Text("Writes a new standalone MLX checkpoint under Pip's models folder. The base model directory is never modified. This can use several GB of disk and unloads the current chat model while fusing.")
            }
            .confirmationDialog(
                "Delete this adapter?",
                isPresented: Binding(
                    get: { pendingDeleteId != nil },
                    set: { if !$0 { pendingDeleteId = nil } }
                ),
                titleVisibility: .visible
            ) {
                Button("Delete adapter", role: .destructive) {
                    if let id = pendingDeleteId {
                        Task { await store.delete(adapterId: id) }
                    }
                    pendingDeleteId = nil
                }
                Button("Cancel", role: .cancel) { pendingDeleteId = nil }
            } message: {
                Text("Removes the adapter directory from Pip's private adapter storage. This cannot be undone.")
            }
        }

        @ViewBuilder
        private var messages: some View {
            if let error = store.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("weights.adapters.live.error")
            } else if let status = store.statusMessage {
                Label(status, systemImage: "checkmark.circle")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("weights.adapters.live.status")
            }
            if store.isBusy || store.isFusing {
                HStack(spacing: 6) {
                    ProgressView().controlSize(.small)
                    Text(store.isFusing ? "Fusing into a cloned checkpoint…" : "Updating adapter…")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                }
                .accessibilityElement(children: .combine)
            }
        }

        @ViewBuilder
        private var activeSection: some View {
            if let activeId = store.activeAdapterId {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Text("Active: \(store.activeAdapterName ?? activeId)")
                            .font(.system(size: 12, weight: .semibold))
                        Text(store.isBypassedToBase ? "Base (0.00×)" : store.formattedScale)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundStyle(Color.accentColor)
                        Spacer()
                        Button(store.isBypassedToBase ? "Use LoRA (1.00×)" : "Compare Base (0.00×)") {
                            Task { await store.applyScale(store.isBypassedToBase ? 1.0 : 0.0) }
                        }
                        .disabled(store.isBusy)
                        .accessibilityIdentifier("weights.adapters.live.base-toggle")
                        .accessibilityLabel(Text(store.isBypassedToBase ? "Switch back to the LoRA adapter at scale 1.0" : "Bypass the adapter with scale 0.0 to compare against Base"))
                        Button("Detach") {
                            Task { await store.detach() }
                        }
                        .disabled(store.isBusy)
                        .accessibilityIdentifier("weights.adapters.live.detach")
                        .accessibilityLabel(Text("Detach the active LoRA adapter and revert to Base weights"))
                    }
                    HStack(spacing: 8) {
                        Text("Adapter Scale")
                            .font(.system(size: 11))
                        Slider(
                            value: $store.adapterScale,
                            in: 0.0...2.0,
                            step: 0.05,
                            onEditingChanged: { editing in
                                if !editing {
                                    Task { await store.applyScale(store.adapterScale) }
                                }
                            }
                        )
                        .disabled(store.isBusy)
                        .accessibilityIdentifier("weights.adapters.live.scale")
                        .accessibilityLabel(Text("Adapter scale from 0.0 (Base) to 2.0"))
                        .accessibilityValue(Text(store.formattedScale))
                        Text(store.formattedScale)
                            .font(.system(size: 10, design: .monospaced))
                            .frame(width: 48, alignment: .trailing)
                    }
                    if let path = store.activeAdapterPath {
                        Text(path)
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                    }
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.accentColor.opacity(0.06)))
                .accessibilityElement(children: .contain)
                .accessibilityIdentifier("weights.adapters.live.active")
            } else {
                Text("No adapter attached · Local MLX chat runs on Base weights.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("weights.adapters.live.base")
            }
        }

        private func adapterRow(_ adapter: LabLoraAdapter) -> some View {
            let isActive = adapter.adapterId == store.activeAdapterId
            let rankText = adapter.rankValue.map { "r \($0)" } ?? "r —"
            let alphaText = adapter.alphaValue.map { "alpha \($0)" } ?? "alpha —"
            return VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 8) {
                    Image(systemName: isActive ? "bolt.circle.fill" : "circle.dashed")
                        .foregroundStyle(isActive ? Color.accentColor : Color.secondary)
                        .accessibilityHidden(true)
                    Text(adapter.name)
                        .font(.system(size: 11, weight: .medium))
                        .lineLimit(1)
                    Text(adapter.provenanceLabel)
                        .font(.system(size: 9, weight: .semibold))
                        .padding(.horizontal, 5)
                        .padding(.vertical, 1)
                        .background(Capsule().fill(Color.secondary.opacity(0.12)))
                    Spacer()
                    if isActive {
                        Button("Detach") { Task { await store.detach() } }
                            .disabled(store.isBusy)
                            .accessibilityIdentifier("weights.adapters.live.row-detach.\(adapter.adapterId)")
                            .accessibilityLabel(Text("Detach adapter \(adapter.name)"))
                    } else {
                        Button("Attach") { Task { await store.activate(adapterId: adapter.adapterId, scale: 1.0) } }
                            .disabled(store.isBusy || adapter.status != "completed")
                            .accessibilityIdentifier("weights.adapters.live.attach.\(adapter.adapterId)")
                            .accessibilityLabel(Text("Attach adapter \(adapter.name) to Local MLX at scale 1.0"))
                    }
                    Button("Fuse to Cloned Model") { pendingFuseId = adapter.adapterId }
                        .disabled(store.isFusing || store.isBusy || adapter.status != "completed")
                        .accessibilityIdentifier("weights.adapters.live.fuse.\(adapter.adapterId)")
                        .accessibilityLabel(Text("Fuse adapter \(adapter.name) into a new cloned checkpoint"))
                    Button("Delete") { pendingDeleteId = adapter.adapterId }
                        .disabled(isActive || store.isBusy)
                        .help(isActive ? "Detach this adapter before deleting it" : "Delete this adapter")
                        .accessibilityIdentifier("weights.adapters.live.delete.\(adapter.adapterId)")
                        .accessibilityLabel(Text(isActive ? "Delete disabled while adapter \(adapter.name) is active" : "Delete adapter \(adapter.name)"))
                }
                Text("base \(adapter.baseModel) · dataset \(adapter.shortDatasetHash) · val loss \(adapter.valLossLabel) · train loss \(adapter.trainLossLabel)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text("\(rankText) · \(alphaText) · steps \(adapter.stepsCompleted)/\(adapter.totalSteps) · \(adapter.status) · base untouched \(adapter.baseWeightsVerifiedUntouched ? "verified" : "unverified")")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            .padding(.vertical, 2)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("weights.adapters.live.row.\(adapter.adapterId)")
            .accessibilityLabel(
                Text("LoRA adapter \(adapter.name), \(adapter.provenanceLabel), base \(adapter.baseModel), validation loss \(adapter.valLossLabel)\(isActive ? ", active" : "")")
            )
        }
    }
}
