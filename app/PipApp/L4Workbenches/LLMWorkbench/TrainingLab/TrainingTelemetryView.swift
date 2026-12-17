// Live training telemetry panel (M8·1): loss curve, gradient norm, KL
// divergence, learning rate, memory usage, tokens/sec and hard budget caps.

import SwiftUI

public struct TrainingTelemetryPointSnapshot: Identifiable, Equatable, Sendable {
    public let id: Int
    public let step: Int
    public let loss: Double
    public let gradNorm: Double
    public let klDivergence: Double
    public let learningRate: Double
    public let memoryBytes: Int
    public let tokensPerSec: Double
    public let wallSeconds: Double

    public init(
        step: Int,
        loss: Double,
        gradNorm: Double,
        klDivergence: Double = 0.0,
        learningRate: Double,
        memoryBytes: Int,
        tokensPerSec: Double,
        wallSeconds: Double = 0.0
    ) {
        self.id = step
        self.step = step
        self.loss = loss
        self.gradNorm = gradNorm
        self.klDivergence = klDivergence
        self.learningRate = learningRate
        self.memoryBytes = memoryBytes
        self.tokensPerSec = tokensPerSec
        self.wallSeconds = wallSeconds
    }

    public var memoryLabel: String { TrainingDisplay.mebibytes(memoryBytes) }
    public var lossLabel: String { TrainingDisplay.decimal(loss) }
    public var gradNormLabel: String { TrainingDisplay.decimal(gradNorm) }
    public var klLabel: String { TrainingDisplay.decimal(klDivergence) }
    public var lrLabel: String { TrainingDisplay.decimal(learningRate, places: 8) }
    public var tokensPerSecLabel: String { TrainingDisplay.oneDecimal(tokensPerSec) }
}

public struct TrainingBudgetStatus: Equatable, Sendable {
    public let maxSteps: Int
    public let maxWallSeconds: Double
    public let maxPeakMemoryBytes: Int
    public let maxDiskBytes: Int
    public let currentStep: Int
    public let currentWallSeconds: Double
    public let currentMemoryBytes: Int
    public let currentDiskBytes: Int
    public let status: String

    public init(
        maxSteps: Int = 0,
        maxWallSeconds: Double = 0.0,
        maxPeakMemoryBytes: Int = 0,
        maxDiskBytes: Int = 0,
        currentStep: Int = 0,
        currentWallSeconds: Double = 0.0,
        currentMemoryBytes: Int = 0,
        currentDiskBytes: Int = 0,
        status: String = "idle"
    ) {
        self.maxSteps = maxSteps
        self.maxWallSeconds = maxWallSeconds
        self.maxPeakMemoryBytes = maxPeakMemoryBytes
        self.maxDiskBytes = maxDiskBytes
        self.currentStep = currentStep
        self.currentWallSeconds = currentWallSeconds
        self.currentMemoryBytes = currentMemoryBytes
        self.currentDiskBytes = currentDiskBytes
        self.status = status
    }

    public var memoryLabel: String { TrainingDisplay.mebibytes(maxPeakMemoryBytes) }
    public var diskLabel: String { TrainingDisplay.mebibytes(maxDiskBytes) }
    public var summary: String {
        "step \(currentStep)/\(maxSteps) · wall \(TrainingDisplay.oneDecimal(currentWallSeconds))/\(TrainingDisplay.oneDecimal(maxWallSeconds))s · peak memory \(TrainingDisplay.mebibytes(currentMemoryBytes))/\(memoryLabel) · disk \(TrainingDisplay.mebibytes(currentDiskBytes))/\(diskLabel) · \(status)"
    }
}

public struct TrainingTelemetryView: View {
    public let points: [TrainingTelemetryPointSnapshot]
    public let budget: TrainingBudgetStatus
    public let onPause: () -> Void
    public let onStop: () -> Void
    public let onResume: () -> Void
    /// P2·2: when non-nil the panel configures and drives a real MLX LoRA job
    /// over `/v1/labs/training/lora` and renders its SSE step telemetry.
    public let liveStore: PipTrainingStore?
    /// Model ids offered when the daemon reports no local MLX checkpoints.
    public let fallbackModels: [String]
    /// Called after a live job completes (e.g. to refresh the adapter list).
    public let onTrainingCompleted: (() -> Void)?

    public init(
        points: [TrainingTelemetryPointSnapshot] = [],
        budget: TrainingBudgetStatus = TrainingBudgetStatus(),
        onPause: @escaping () -> Void = {},
        onStop: @escaping () -> Void = {},
        onResume: @escaping () -> Void = {},
        liveStore: PipTrainingStore? = nil,
        fallbackModels: [String] = [],
        onTrainingCompleted: (() -> Void)? = nil
    ) {
        self.points = points
        self.budget = budget
        self.onPause = onPause
        self.onStop = onStop
        self.onResume = onResume
        self.liveStore = liveStore
        self.fallbackModels = fallbackModels
        self.onTrainingCompleted = onTrainingCompleted
    }

    public var body: some View {
        Group {
            if let liveStore {
                LiveRunPanel(
                    store: liveStore,
                    fallbackModels: fallbackModels,
                    onTrainingCompleted: onTrainingCompleted
                )
            } else {
                sampleBody
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("training.telemetry.root")
        .accessibilityLabel(
            Text("Training telemetry. \(L4Isolation.badge). Isolated predict-only training. Live loss curve, gradient norm, KL divergence, learning rate, memory usage, tokens per second and explicit step, wall-clock, memory and disk caps.")
        )
        .accessibilityHint(
            Text("Watch live telemetry and cooperatively pause, stop or resume bounded training.")
        )
    }

    /// Offline M8·1 reference panel (sample fixtures, no daemon attached).
    private var sampleBody: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 10) {
                Text("Live training telemetry")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text(budget.status)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            lossCurve
            if let latest = points.last {
                HStack(spacing: 14) {
                    Text("step \(latest.step)")
                    Text("loss \(latest.lossLabel)")
                    Text("grad_norm \(latest.gradNormLabel)")
                    Text("kl_divergence \(latest.klLabel)")
                    Text("lr \(latest.lrLabel)")
                    Text("memory \(latest.memoryLabel)")
                    Text("tokens/sec \(latest.tokensPerSecLabel)")
                }
                .font(.system(size: 10, design: .monospaced))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.telemetry.latest")
                .accessibilityLabel(
                    Text("Step \(latest.step), loss \(latest.lossLabel), gradient norm \(latest.gradNormLabel), K L divergence \(latest.klLabel), learning rate \(latest.lrLabel), memory \(latest.memoryLabel), tokens per second \(latest.tokensPerSecLabel).")
                )
            } else {
                Text("No telemetry points recorded yet.")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
            }
            Text(budget.summary)
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("training.telemetry.budget")
                .accessibilityLabel(Text("Hard budget caps. \(budget.summary)."))
            HStack(spacing: 8) {
                Button("Pause") { onPause() }
                    .keyboardShortcut("p", modifiers: [.command])
                    .accessibilityIdentifier("training.telemetry.pause")
                    .accessibilityLabel(Text("Pause training cooperatively and save an atomic checkpoint"))
                Button("Stop") { onStop() }
                    .keyboardShortcut(".", modifiers: [.command])
                    .accessibilityIdentifier("training.telemetry.stop")
                    .accessibilityLabel(Text("Stop training cooperatively and save an atomic checkpoint"))
                Button("Resume") { onResume() }
                    .keyboardShortcut(.return, modifiers: [.command, .shift])
                    .accessibilityIdentifier("training.telemetry.resume")
                    .accessibilityLabel(Text("Resume training from the latest verified checkpoint"))
            }
            if points.count > 1 {
                Text("loss curve points: \(points.count)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.telemetry.loss-curve-count")
            }
        }
    }

    private var lossCurve: some View {
        GeometryReader { geometry in
            Path { path in
                guard points.count > 1 else { return }
                let losses = points.map { $0.loss }
                let minimum = losses.min() ?? 0.0
                let maximum = losses.max() ?? 1.0
                let span = max(maximum - minimum, 1e-9)
                let width = geometry.size.width
                let height = geometry.size.height
                for (index, point) in points.enumerated() {
                    let x = width * CGFloat(index) / CGFloat(max(points.count - 1, 1))
                    let normalized = (point.loss - minimum) / span
                    let y = height * CGFloat(1.0 - normalized)
                    if index == 0 {
                        path.move(to: CGPoint(x: x, y: y))
                    } else {
                        path.addLine(to: CGPoint(x: x, y: y))
                    }
                }
            }
            .stroke(Color.accentColor, lineWidth: 1.5)
        }
        .frame(height: 72)
        .background(RoundedRectangle(cornerRadius: 4).fill(Color.accentColor.opacity(0.06)))
        .accessibilityIdentifier("training.telemetry.loss-curve")
        .accessibilityLabel(
            Text("Loss curve with \(points.count) point(s).")
        )
    }
}

// MARK: - P2·2 live MLX LoRA run panel (real /v1/labs/training/lora + SSE)

extension TrainingTelemetryView {
    struct LiveRunPanel: View {
        @ObservedObject var store: PipTrainingStore
        let fallbackModels: [String]
        let onTrainingCompleted: (() -> Void)?

        var body: some View {
            VStack(alignment: .leading, spacing: 12) {
                header
                messages
                configuration
                controls
                Divider()
                telemetry
            }
            .task {
                if store.datasets.isEmpty || store.capabilities == nil {
                    await store.refresh(fallbackModels: fallbackModels)
                }
            }
        }

        private var statusText: String {
            if store.isStartingJob { return "starting" }
            return store.jobStatus?.rawValue ?? "idle"
        }

        private var header: some View {
            HStack(spacing: 10) {
                Text("Live MLX LoRA training")
                    .font(.system(size: 14, weight: .semibold))
                Text(L4Isolation.badge)
                    .font(.system(size: 10, weight: .semibold))
                Spacer()
                Text(store.isConnected ? store.provenance.label : "Sample")
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.accentColor.opacity(store.isConnected ? 0.16 : 0.06)))
                    .accessibilityIdentifier("training.telemetry.live.provenance")
                    .accessibilityLabel(Text("Runtime provenance \(store.isConnected ? store.provenance.label : "Sample")"))
                Text(statusText)
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("training.telemetry.live.status")
                    .accessibilityLabel(Text("Job status \(statusText)"))
            }
        }

        @ViewBuilder
        private var messages: some View {
            if let error = store.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.system(size: 11))
                    .foregroundStyle(Color.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.telemetry.live.error")
            } else if let status = store.statusMessage {
                Label(status, systemImage: "info.circle")
                    .font(.system(size: 11))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("training.telemetry.live.message")
            }
        }

        private var configuration: some View {
            let models = store.candidateModelIds(fallbackModels: fallbackModels)
            return VStack(alignment: .leading, spacing: 8) {
                Text("Configuration")
                    .font(.system(size: 12, weight: .semibold))
                HStack(spacing: 10) {
                    Picker("Base model", selection: $store.selectedBaseModel) {
                        if models.isEmpty {
                            Text("No local MLX model").tag("")
                        }
                        ForEach(models, id: \.self) { model in
                            Text(model).tag(model)
                        }
                    }
                    .frame(maxWidth: 360)
                    .accessibilityIdentifier("training.telemetry.live.base-model")
                    Picker("Dataset", selection: $store.selectedDatasetId) {
                        if store.datasets.isEmpty {
                            Text("Curate a dataset first").tag("")
                        }
                        ForEach(store.datasets) { dataset in
                            Text("\(dataset.name) (\(dataset.trainCount)/\(dataset.validCount))").tag(dataset.datasetId)
                        }
                    }
                    .frame(maxWidth: 320)
                    .accessibilityIdentifier("training.telemetry.live.dataset")
                }
                HStack(spacing: 10) {
                    TextField("Adapter name (optional)", text: $store.adapterNameDraft)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 240)
                        .accessibilityLabel(Text("Adapter name"))
                    Picker("Rank r", selection: $store.loraRank) {
                        ForEach(PipTrainingStore.rankOptions, id: \.self) { rank in
                            Text("\(rank)").tag(rank)
                        }
                    }
                    .frame(maxWidth: 130)
                    .accessibilityIdentifier("training.telemetry.live.rank")
                    Stepper("alpha \(TrainingDisplay.oneDecimal(store.loraAlpha))", value: $store.loraAlpha, in: 1...256, step: 1)
                        .font(.system(size: 11))
                        .accessibilityIdentifier("training.telemetry.live.alpha")
                    Stepper("layers \(store.numLayers)", value: $store.numLayers, in: 1...64)
                        .font(.system(size: 11))
                        .accessibilityIdentifier("training.telemetry.live.layers")
                }
                HStack(spacing: 6) {
                    Text("Target modules")
                        .font(.system(size: 11))
                    ForEach(PipTrainingStore.availableTargetModules, id: \.self) { module in
                        Toggle(module, isOn: Binding(
                            get: { store.targetModules.contains(module) },
                            set: { _ in store.toggleTargetModule(module) }
                        ))
                        .toggleStyle(.checkbox)
                        .font(.system(size: 10, design: .monospaced))
                        .accessibilityIdentifier("training.telemetry.live.target.\(module)")
                    }
                }
                HStack(spacing: 10) {
                    Picker("LR", selection: $store.learningRate) {
                        ForEach(PipTrainingStore.learningRatePresets, id: \.self) { rate in
                            Text(TrainingDisplay.decimal(rate, places: 6)).tag(rate)
                        }
                    }
                    .frame(maxWidth: 150)
                    .accessibilityIdentifier("training.telemetry.live.lr")
                    Picker("Schedule", selection: $store.lrSchedule) {
                        ForEach(PipTrainingStore.scheduleOptions, id: \.self) { option in
                            Text(option).tag(option)
                        }
                    }
                    .frame(maxWidth: 170)
                    .accessibilityIdentifier("training.telemetry.live.schedule")
                    Stepper("steps \(store.totalSteps)", value: $store.totalSteps, in: 1...5000, step: 10)
                        .font(.system(size: 11))
                        .accessibilityIdentifier("training.telemetry.live.steps")
                    Stepper("warmup \(store.warmupSteps)", value: $store.warmupSteps, in: 0...500)
                        .font(.system(size: 11))
                }
                HStack(spacing: 10) {
                    Text("dropout \(TrainingDisplay.decimal(store.loraDropout, places: 2))")
                        .font(.system(size: 11))
                    Slider(value: $store.loraDropout, in: 0...0.5, step: 0.05)
                        .frame(maxWidth: 140)
                        .accessibilityIdentifier("training.telemetry.live.dropout")
                        .accessibilityLabel(Text("LoRA dropout"))
                    Stepper("batch \(store.batchSize)", value: $store.batchSize, in: 1...16)
                        .font(.system(size: 11))
                    Stepper("max seq \(store.maxSeqLength)", value: $store.maxSeqLength, in: 128...8192, step: 128)
                        .font(.system(size: 11))
                    Toggle("Grad checkpointing", isOn: $store.gradCheckpoint)
                        .toggleStyle(.checkbox)
                        .font(.system(size: 11))
                        .accessibilityIdentifier("training.telemetry.live.grad-checkpoint")
                }
            }
            .disabled(store.isRunning || store.isPaused || store.isStartingJob)
        }

        private var controls: some View {
            HStack(spacing: 8) {
                Button("Start LoRA training") {
                    Task { await store.startTraining(onCompleted: onTrainingCompleted) }
                }
                .disabled(!store.canStartTraining || store.isPaused)
                .keyboardShortcut(.return, modifiers: [.command])
                .accessibilityIdentifier("training.telemetry.live.start")
                .accessibilityLabel(Text("Start a live MLX LoRA training job with this configuration"))
                Button("Pause") { Task { await store.pauseTraining() } }
                    .disabled(!store.isRunning)
                    .keyboardShortcut("p", modifiers: [.command])
                    .accessibilityIdentifier("training.telemetry.live.pause")
                    .accessibilityLabel(Text("Pause training and save a checkpoint"))
                Button("Resume") { Task { await store.resumeTraining(onCompleted: onTrainingCompleted) } }
                    .disabled(!store.isPaused)
                    .keyboardShortcut(.return, modifiers: [.command, .shift])
                    .accessibilityIdentifier("training.telemetry.live.resume")
                    .accessibilityLabel(Text("Resume training from the saved checkpoint"))
                Button("Cancel") { Task { await store.cancelTraining() } }
                    .disabled(!(store.isRunning || store.isPaused))
                    .keyboardShortcut(".", modifiers: [.command])
                    .accessibilityIdentifier("training.telemetry.live.cancel")
                    .accessibilityLabel(Text("Cancel the training job"))
                Spacer()
                if let job = store.activeJob {
                    Text("job \(TrainingDisplay.prefix(job.id, length: 16))")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                }
            }
        }

        private var telemetry: some View {
            let history = store.stepHistory
            return VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text("step \(store.currentStep)/\(store.totalSteps)")
                        .font(.system(size: 11, design: .monospaced))
                    ProgressView(value: store.progressFraction)
                        .frame(maxWidth: 260)
                        .accessibilityIdentifier("training.telemetry.live.progress")
                        .accessibilityLabel(Text("Training progress"))
                        .accessibilityValue(Text("\(Int((store.progressFraction * 100).rounded())) percent"))
                    Spacer()
                }
                HStack(spacing: 14) {
                    Text(store.formattedLossSummary)
                    Text(store.formattedThroughputSummary)
                    Text(store.formattedMemorySummary)
                }
                .font(.system(size: 10, design: .monospaced))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("training.telemetry.live.latest")
                if history.isEmpty {
                    Text("No step telemetry yet. Start a job to stream live train/val loss, grad norm, tokens/s and Metal memory.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                } else {
                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], alignment: .leading, spacing: 10) {
                        MetricSparkline(
                            title: "train loss",
                            values: history.map(\.trainLoss),
                            secondary: history.compactMap(\.valLoss),
                            secondaryTitle: "val loss",
                            identifier: "training.telemetry.live.loss-chart"
                        )
                        MetricSparkline(
                            title: "grad norm",
                            values: history.map(\.gradNorm),
                            identifier: "training.telemetry.live.grad-norm-chart"
                        )
                        MetricSparkline(
                            title: "tokens/s",
                            values: history.map(\.tokensPerSec),
                            identifier: "training.telemetry.live.tps-chart"
                        )
                        MetricSparkline(
                            title: "Metal active GB",
                            values: history.map(\.activeMemoryGb),
                            secondary: history.map(\.peakMemoryGb),
                            secondaryTitle: "peak GB",
                            identifier: "training.telemetry.live.memory-chart"
                        )
                    }
                }
                if let checkpoint = store.lastCheckpointPath {
                    Text("checkpoint \(checkpoint)")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .accessibilityIdentifier("training.telemetry.live.checkpoint")
                }
                if let adapterId = store.lastCompletedAdapterId {
                    Text("Adapter \(adapterId) is ready. Attach it from Weights → LoRA adapters to route Local MLX chat through it.")
                        .font(.system(size: 11))
                        .foregroundStyle(.secondary)
                        .accessibilityIdentifier("training.telemetry.live.completed")
                }
            }
        }
    }

    /// Minimal dependency-free sparkline for one live metric (plus an optional
    /// overlaid secondary series, e.g. val loss over train loss).
    struct MetricSparkline: View {
        let title: String
        let values: [Double]
        var secondary: [Double] = []
        var secondaryTitle: String = ""
        let identifier: String

        var body: some View {
            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(title)
                        .font(.system(size: 10, weight: .medium))
                    Text(values.last.map { TrainingDisplay.decimal($0, places: 4) } ?? "—")
                        .font(.system(size: 10, design: .monospaced))
                        .foregroundStyle(.secondary)
                    if !secondary.isEmpty {
                        Text("· \(secondaryTitle) \(secondary.last.map { TrainingDisplay.decimal($0, places: 4) } ?? "—")")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                }
                GeometryReader { geometry in
                    let all = values + secondary
                    let minimum = all.min() ?? 0.0
                    let maximum = all.max() ?? 1.0
                    ZStack {
                        line(values, in: geometry.size, minimum: minimum, maximum: maximum)
                            .stroke(Color.accentColor, lineWidth: 1.5)
                        if secondary.count > 1 {
                            line(secondary, in: geometry.size, minimum: minimum, maximum: maximum)
                                .stroke(Color.secondary, style: StrokeStyle(lineWidth: 1.2, dash: [3, 2]))
                        }
                    }
                }
                .frame(height: 56)
                .background(RoundedRectangle(cornerRadius: 4).fill(Color.accentColor.opacity(0.06)))
            }
            .accessibilityElement(children: .ignore)
            .accessibilityIdentifier(identifier)
            .accessibilityLabel(Text("\(title) chart with \(values.count) points"))
            .accessibilityValue(Text(values.last.map { "latest \(TrainingDisplay.decimal($0, places: 4))" } ?? "no data"))
        }

        private func line(_ series: [Double], in size: CGSize, minimum: Double, maximum: Double) -> Path {
            Path { path in
                guard series.count > 1 else { return }
                let span = max(maximum - minimum, 1e-9)
                for (index, value) in series.enumerated() {
                    let x = size.width * CGFloat(index) / CGFloat(max(series.count - 1, 1))
                    let y = size.height * CGFloat(1.0 - (value - minimum) / span)
                    if index == 0 {
                        path.move(to: CGPoint(x: x, y: y))
                    } else {
                        path.addLine(to: CGPoint(x: x, y: y))
                    }
                }
            }
        }
    }
}
