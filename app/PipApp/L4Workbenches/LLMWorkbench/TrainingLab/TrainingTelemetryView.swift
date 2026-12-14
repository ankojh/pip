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

    public init(
        points: [TrainingTelemetryPointSnapshot] = [],
        budget: TrainingBudgetStatus = TrainingBudgetStatus(),
        onPause: @escaping () -> Void = {},
        onStop: @escaping () -> Void = {},
        onResume: @escaping () -> Void = {}
    ) {
        self.points = points
        self.budget = budget
        self.onPause = onPause
        self.onStop = onStop
        self.onResume = onResume
    }

    public var body: some View {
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
