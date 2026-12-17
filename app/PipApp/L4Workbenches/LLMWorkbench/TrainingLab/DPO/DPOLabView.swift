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
    /// P4·1: when non-nil the lab drives real `/v1/labs/preferences` captures and
    /// `/v1/labs/training/dpo` SSE jobs instead of the offline sample fixture.
    public let liveStore: PipDPOStore?

    public init(
        beta: Double = 0.1,
        reference: DPOFrozenReferenceSnapshot = DPOFrozenReferenceSnapshot(),
        klStatus: DPOKLStatusSnapshot = DPOKLStatusSnapshot(),
        pairs: [DPOPreferencePairSnapshot] = [],
        validationSummary: String = "Held-out sandbox_validation evaluation not run yet",
        onPause: @escaping () -> Void = {},
        onStop: @escaping () -> Void = {},
        onResume: @escaping () -> Void = {},
        liveStore: PipDPOStore? = nil
    ) {
        self.beta = beta
        self.reference = reference
        self.klStatus = klStatus
        self.pairs = pairs
        self.validationSummary = validationSummary
        self.onPause = onPause
        self.onStop = onStop
        self.onResume = onResume
        self.liveStore = liveStore
    }

    /// The configured beta of a live run, else the fixture value.
    private var effectiveBeta: Double {
        liveStore?.beta ?? beta
    }

    private static let identityUnavailable = "unavailable"

    private func liveReferenceIdentity(_ store: PipDPOStore) -> [(String, String)] {
        func display(_ value: String?) -> String {
            let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            return trimmed.isEmpty ? Self.identityUnavailable : trimmed
        }

        let base: String?
        let datasetHash: String?
        if let job = store.activeJob {
            base = job.modelId
            if case let .string(hash)? = job.metadata["dataset_sha256"] {
                datasetHash = hash
            } else {
                datasetHash = nil
            }
        } else {
            base = store.selectedBaseModel
            datasetHash = store.selectedDataset?.datasetSha256
        }
        return [
            ("base_model", display(base)),
            ("base_weights_sha256", Self.identityUnavailable),
            ("tokenizer_id", display(store.liveTokenizerId)),
            ("dataset_sha256", display(datasetHash)),
            ("reference_mode", display(store.displayedReferenceMode)),
        ]
    }

    /// One spoken line describing the reference identity for VoiceOver.
    var referenceIdentitySummary: String {
        guard let liveStore else { return reference.summary }
        return liveReferenceIdentity(liveStore)
            .map { "\($0.0) \($0.1)" }
            .joined(separator: ", ")
    }

    private var effectiveKLSummary: String {
        liveStore?.klStatusSummary ?? klStatus.summary
    }

    @ViewBuilder public var body: some View {
        if let liveStore {
            LiveContent(store: liveStore) {
                panel(liveStore: liveStore)
            }
        } else {
            panel(liveStore: nil)
        }
    }

    private struct LiveContent<Content: View>: View {
        @ObservedObject var store: PipDPOStore
        let content: () -> Content

        var body: some View { content() }
    }

    private func panel(liveStore: PipDPOStore?) -> some View {
        Group {
            if let liveStore {
                ScrollView {
                    labBody(liveStore: liveStore)
                }
            } else {
                labBody(liveStore: nil)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.dpo.root")
        .accessibilityLabel(
            Text("DPO Preference Lab. \(L4Isolation.badge). Isolated predict-only DPO research. Beta \(TrainingDisplay.decimal(effectiveBeta)). Frozen reference \(referenceIdentitySummary). \(effectiveKLSummary). Held-out validation does not grant live promotion.")
        )
        .accessibilityHint(
            Text("Inspect the exact DPO objective and axes, prompt-masked response-supervised preference pairs, frozen reference identity, honest KL status and the M9-gated promotion boundary.")
        )
    }

    @ViewBuilder
    private func labBody(liveStore: PipDPOStore?) -> some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            frozenReferenceBadge
            DPOObjectiveCardView(beta: effectiveBeta, liveStore: liveStore)
            if let liveStore {
                LiveDPORunPanel(store: liveStore)
            }
            PreferencePairInspectorView(pairs: pairs, liveStore: liveStore)
            klStatusCard
            promotionBoundary
            controls
        }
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
            if let liveStore {
                Text(liveStore.isConnected ? liveStore.provenance.label : "Sample Fixture")
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(
                        Capsule().fill(
                            Color.accentColor.opacity(liveStore.isConnected ? 0.16 : 0.06)
                        )
                    )
                    .accessibilityIdentifier("training.dpo.provenance")
                    .accessibilityLabel(
                        Text("Runtime provenance \(liveStore.isConnected ? liveStore.provenance.label : "Sample Fixture")")
                    )
            }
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
        // `reference` is the offline M8·2 fixture identity and is shown only in
        // sample mode; a live run renders exactly what the engine reported.
        let isFrozen = liveStore == nil ? reference.frozen : true
        let updatedByOptimizer = liveStore == nil ? reference.updatedByOptimizer : false
        return VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Image(systemName: "snowflake")
                Text("Frozen reference model")
                    .font(.system(size: 12, weight: .semibold))
                Spacer()
                Text(isFrozen ? "reference_frozen = true" : "reference_frozen = false")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(isFrozen ? Color.accentColor : Color.red)
            }
            if let liveStore {
                ForEach(liveReferenceIdentity(liveStore), id: \.0) { field in
                    Text("\(field.0) = \(field.1)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                        .accessibilityIdentifier("training.dpo.reference-identity.\(field.0)")
                        .accessibilityLabel(Text("\(field.0) \(field.1)"))
                }
                Text("reference_updated_by_optimizer = false")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            } else {
                Text(reference.summary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                Text("reference_updated_by_optimizer = \(updatedByOptimizer ? "true" : "false") · dataset_sha256 \(TrainingDisplay.prefix(reference.datasetSHA256))…")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            if let liveStore {
                Text("The policy and reference share one base checkpoint. Optional parity verification temporarily loads a second checkpoint.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.reference-shared-base")
                Text(liveStore.referenceSummary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(
                        liveStore.referenceCheck.map { $0.withinTolerance ? Color.secondary : Color.red }
                            ?? Color.secondary
                    )
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.reference-parity")
                    .accessibilityLabel(Text(liveStore.referenceSummary))
            }
        }
        .padding(10)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.dpo.reference-badge")
        .accessibilityLabel(
            Text("Frozen reference model \(referenceIdentitySummary). Reference frozen \(String(isFrozen)), updated by optimizer \(String(updatedByOptimizer)).")
        )
    }

    private var klStatusCard: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Measured KL status")
                .font(.system(size: 12, weight: .semibold))
            Text(effectiveKLSummary)
                .font(.system(size: 11))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("beta is NOT a measured KL divergence; KL is recorded only with an explicit estimator name (for example schulman_k1_nats or schulman_k3_nats) and nats units, otherwise an absent_reason is shown.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("training.dpo.kl-status")
        .accessibilityLabel(
            Text("KL status. \(effectiveKLSummary). Beta is not a measured KL divergence.")
        )
    }

    private var promotionBoundary: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Held-out promotion boundary")
                .font(.system(size: 12, weight: .semibold))
            Text("No training result auto-promotes. Held-out validation on the non-frozen sandbox_validation split does not grant live promotion; optional promotion requires an external policy and M9 release gate and delegates exclusively to M5·3 AtomicProfilePointerService through the M8·1 TrainingPromotionService, with one-click rollback.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text(effectiveValidationSummary)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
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

    /// The engine's own held-out status when a store is attached, else the fixture line.
    private var effectiveValidationSummary: String {
        guard let liveStore else { return validationSummary }
        let heldOut = liveStore.heldOutPairs.count
        if heldOut == 0 {
            return "No held-out preference pairs captured yet; import or mark some before claiming a held-out result."
        }
        return "\(heldOut) held-out preference pair(s) are stored outside pairs.jsonl and were excluded from every training step of this run."
    }

    private var controls: some View {
        HStack(spacing: 8) {
            Button("Pause") {
                if let liveStore {
                    Task { await liveStore.pauseTraining() }
                } else {
                    onPause()
                }
            }
            .disabled(liveStore.map { !$0.isRunning } ?? false)
            .keyboardShortcut("p", modifiers: [.command, .shift])
            .accessibilityIdentifier("training.dpo.pause")
            .accessibilityLabel(Text("Pause DPO training after the current step"))
            Button("Stop") {
                if let liveStore {
                    Task { await liveStore.cancelTraining() }
                } else {
                    onStop()
                }
            }
            .disabled(liveStore.map { !$0.isRunning && !$0.isPaused } ?? false)
            .keyboardShortcut(".", modifiers: [.command])
            .accessibilityIdentifier("training.dpo.stop")
            .accessibilityLabel(Text("Stop and cancel DPO training"))
            Button("Resume") {
                if let liveStore {
                    Task { await liveStore.resumeTraining() }
                } else {
                    onResume()
                }
            }
            .disabled(liveStore.map { !$0.isPaused } ?? false)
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

// MARK: - P4·1 live DPO run panel (real /v1/labs/training/dpo)

extension DPOLabView {
    /// Hyperparameters, the bounded-run launcher and the live reward / KL curves
    /// for one real MLX DPO job. Every number comes from the engine's SSE stream.
    struct LiveDPORunPanel: View {
        @ObservedObject var store: PipDPOStore
        @Environment(\.pipAvailableMlxModels) private var fallbackModels

        var body: some View {
            VStack(alignment: .leading, spacing: 8) {
                configRow
                objectiveRow
                launchRow
                if store.isRunning || store.isPaused || !store.metrics.isEmpty {
                    progressRow
                    curves
                }
            }
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
            .focusable(true)
            .accessibilityElement(children: .contain)
            .accessibilityIdentifier("training.dpo.run")
            .accessibilityLabel(
                Text("Live DPO run panel. \(L4Isolation.badge). Isolated predict-only DPO training on a cloned LoRA adapter; base weights stay immutable.")
            )
        }

        private var configRow: some View {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text("Base model")
                        .font(.system(size: 11, weight: .medium))
                    Picker("Base MLX model", selection: $store.selectedBaseModel) {
                        ForEach(store.candidateModelIds(fallbackModels: fallbackModels), id: \.self) { model in
                            Text(model).tag(model)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 280)
                    .accessibilityIdentifier("training.dpo.run.base-model")
                    .accessibilityLabel(Text("Select the local MLX base checkpoint to train the DPO adapter on"))
                    Spacer()
                }
                HStack(spacing: 6) {
                    Text("Reference")
                        .font(.system(size: 11, weight: .medium))
                    Picker("Reference mode", selection: $store.referenceMode) {
                        ForEach(PipDPOStore.referenceModes, id: \.self) { mode in
                            Text(mode).tag(mode)
                        }
                    }
                    .labelsHidden()
                    .pickerStyle(.segmented)
                    .frame(maxWidth: 220)
                    .accessibilityIdentifier("training.dpo.run.reference-mode")
                    .accessibilityLabel(
                        Text("Shared-base reference mode: adapter_off recomputes the frozen reference every step, precache computes it once before training")
                    )
                    Toggle("Verify vs standalone base", isOn: $store.verifyReference)
                        .toggleStyle(.checkbox)
                        .accessibilityIdentifier("training.dpo.run.verify-reference")
                        .accessibilityLabel(
                            Text("Verify the adapter-off reference log-probabilities against a standalone frozen base forward pass at step 1")
                        )
                    Spacer()
                }
            }
        }

        private var objectiveRow: some View {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text("beta \(TrainingDisplay.decimal(store.beta, places: 3))")
                        .font(.system(size: 10, design: .monospaced))
                        .frame(width: 92, alignment: .leading)
                    Slider(value: $store.beta, in: 0.01...1.0)
                        .frame(maxWidth: 200)
                        .accessibilityIdentifier("training.dpo.run.beta")
                        .accessibilityLabel(
                            Text("Beta: scales the reference-relative preference objective. Beta is not a measured KL divergence.")
                        )
                    Text("KL estimator")
                        .font(.system(size: 11, weight: .medium))
                    Picker("KL estimator", selection: $store.klEstimator) {
                        ForEach(PipDPOStore.klEstimators, id: \.self) { estimator in
                            Text(estimator).tag(estimator)
                        }
                    }
                    .labelsHidden()
                    .frame(maxWidth: 180)
                    .accessibilityIdentifier("training.dpo.run.kl-estimator")
                    .accessibilityLabel(
                        Text("Token-level KL estimator reported in nats, or none to record an explicit absent reason")
                    )
                    Spacer()
                }
                HStack(spacing: 6) {
                    Text("steps \(store.totalSteps)")
                        .font(.system(size: 10, design: .monospaced))
                        .frame(width: 92, alignment: .leading)
                    Stepper("Total steps", value: $store.totalSteps, in: 1...2_000)
                        .labelsHidden()
                        .accessibilityIdentifier("training.dpo.run.steps")
                        .accessibilityLabel(Text("Total bounded DPO steps"))
                    Text("pairs/step \(store.batchSize)")
                        .font(.system(size: 10, design: .monospaced))
                    Stepper("Pairs per step", value: $store.batchSize, in: 1...32)
                        .labelsHidden()
                        .accessibilityIdentifier("training.dpo.run.batch-size")
                        .accessibilityLabel(Text("Preference pairs per optimizer step"))
                    Text("label_smoothing \(TrainingDisplay.decimal(store.labelSmoothing, places: 2)) · sft_weight \(TrainingDisplay.decimal(store.sftWeight, places: 2))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    Spacer()
                }
            }
        }

        private var launchRow: some View {
            HStack(spacing: 8) {
                Button("Run bounded DPO job") {
                    Task { await store.startTraining() }
                }
                .disabled(!store.canStartTraining)
                .keyboardShortcut(.return, modifiers: [.command])
                .accessibilityIdentifier("training.dpo.run.start")
                .accessibilityLabel(
                    Text("Run a bounded MLX DPO job on the captured preference pairs")
                )
                if store.isStartingJob {
                    ProgressView()
                        .controlSize(.small)
                        .accessibilityHidden(true)
                }
                Spacer()
                Text(store.memorySummary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.dpo.run.memory")
                    .accessibilityLabel(Text("Unified memory. \(store.memorySummary)"))
            }
        }

        private var progressRow: some View {
            VStack(alignment: .leading, spacing: 2) {
                ProgressView(value: store.progressFraction)
                    .accessibilityIdentifier("training.dpo.run.progress")
                    .accessibilityLabel(
                        Text("DPO progress \(TrainingDisplay.decimal(store.progressFraction * 100.0, places: 0)) percent at step \(store.currentStep) of \(store.totalSteps)")
                    )
                if let latest = store.latestMetric {
                    Text("step \(latest.step)/\(latest.totalSteps) · \(latest.pairCount) pair(s) · lr=\(TrainingDisplay.decimal(latest.learningRate, places: 8)) · eta \(TrainingDisplay.oneDecimal(latest.etaSeconds))s")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .accessibilityIdentifier("training.dpo.run.step-line")
                        .accessibilityLabel(
                            Text("Step \(latest.step) of \(latest.totalSteps) over \(latest.pairCount) preference pairs.")
                        )
                }
                if let checkpoint = store.lastCheckpointPath {
                    Text("last checkpoint \(checkpoint)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .accessibilityIdentifier("training.dpo.run.checkpoint")
                        .accessibilityLabel(Text("Last saved adapter checkpoint at \(checkpoint)"))
                }
            }
        }

        private var curves: some View {
            VStack(alignment: .leading, spacing: 4) {
                Text("Live reward margin & KL")
                    .font(.system(size: 11, weight: .semibold))
                sparkline(
                    values: store.metrics.map(\.rewardMargin),
                    identifier: "training.dpo.run.margin-curve",
                    label: "Reward margin curve, chosen minus rejected implicit reward per step"
                )
                Text(marginSummary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.run.margin-summary")
                    .accessibilityLabel(Text(marginSummary))
                sparkline(
                    values: store.metrics.compactMap(\.klDivergence),
                    identifier: "training.dpo.run.kl-curve",
                    label: "Measured KL divergence curve in nats per step"
                )
                Text(store.klStatusSummary)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.dpo.run.kl-summary")
                    .accessibilityLabel(Text(store.klStatusSummary))
            }
        }

        private var marginSummary: String {
            guard let first = store.metrics.first, let last = store.metrics.last else {
                return "No reward margin reported yet."
            }
            guard let delta = store.rewardMarginDelta else {
                return "reward_margin=\(TrainingDisplay.decimal(last.rewardMargin)) after a single step; a trend needs at least two steps."
            }
            let verdict = delta > 0 ? "increased" : (delta < 0 ? "decreased" : "did not move")
            return "reward_margin \(verdict) by \(TrainingDisplay.decimal(delta)) nats: step \(first.step) \(TrainingDisplay.decimal(first.rewardMargin)) → step \(last.step) \(TrainingDisplay.decimal(last.rewardMargin)) · win_accuracy \(TrainingDisplay.decimal(last.winAccuracy, places: 4))"
        }

        /// Minimal dependency-free sparkline over engine-reported values.
        @ViewBuilder
        private func sparkline(
            values: [Double],
            identifier: String,
            label: String
        ) -> some View {
            if values.isEmpty {
                Text("No samples yet.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("\(identifier).empty")
                    .accessibilityLabel(Text("\(label): no samples yet."))
            } else {
                GeometryReader { geometry in
                    let lowest = values.min() ?? 0.0
                    let highest = values.max() ?? 0.0
                    let span = highest - lowest
                    Path { path in
                        for (index, value) in values.enumerated() {
                            let x = values.count > 1
                                ? geometry.size.width * Double(index) / Double(values.count - 1)
                                : geometry.size.width / 2.0
                            let normalized = span > 0 ? (value - lowest) / span : 0.5
                            let y = geometry.size.height * (1.0 - normalized)
                            if index == 0 {
                                path.move(to: CGPoint(x: x, y: y))
                            } else {
                                path.addLine(to: CGPoint(x: x, y: y))
                            }
                        }
                    }
                    .stroke(Color.accentColor, lineWidth: 1.5)
                }
                .frame(height: 36)
                .accessibilityIdentifier(identifier)
                .accessibilityLabel(
                    Text("\(label). \(values.count) samples from \(TrainingDisplay.decimal(values.min() ?? 0.0)) to \(TrainingDisplay.decimal(values.max() ?? 0.0)).")
                )
            }
        }
    }
}
