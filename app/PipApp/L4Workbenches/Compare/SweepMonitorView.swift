// Bounded sweep monitor with explicit candidate, memory and wall-time caps,
// M5·3 ResearchResourcePreflight status and cooperative safe cancellation (M5·4).

import SwiftUI

public struct CompareSweepCandidateRow: Identifiable, Equatable, Sendable {
    public let id: String
    public var state: String
    public let resultHashPrefix: String?

    public init(id: String, state: String, resultHashPrefix: String? = nil) {
        self.id = id
        self.state = state
        self.resultHashPrefix = resultHashPrefix
    }
}

public final class CompareSweepModel: ObservableObject {
    @Published public var candidates: [CompareSweepCandidateRow]
    @Published public var maxCandidates: Int
    @Published public var maxMemoryBytes: Int
    @Published public var maxWallTimeMilliseconds: Int
    @Published public var elapsedMilliseconds: Int
    @Published public var isRunning: Bool
    @Published public var stopReason: String?
    @Published public var preflightPassed: Bool?
    @Published public var preflightPlanSummary: String
    @Published public var preflightBlockedReason: String?

    public init(
        candidates: [CompareSweepCandidateRow],
        maxCandidates: Int,
        maxMemoryBytes: Int,
        maxWallTimeMilliseconds: Int,
        elapsedMilliseconds: Int,
        isRunning: Bool,
        stopReason: String?,
        preflightPassed: Bool?,
        preflightPlanSummary: String,
        preflightBlockedReason: String? = nil
    ) {
        self.candidates = candidates
        self.maxCandidates = maxCandidates
        self.maxMemoryBytes = maxMemoryBytes
        self.maxWallTimeMilliseconds = maxWallTimeMilliseconds
        self.elapsedMilliseconds = elapsedMilliseconds
        self.isRunning = isRunning
        self.stopReason = stopReason
        self.preflightPassed = preflightPassed
        self.preflightPlanSummary = preflightPlanSummary
        self.preflightBlockedReason = preflightBlockedReason
    }

    public var completedCount: Int {
        candidates.filter { $0.state == "completed" }.count
    }

    public var skippedCount: Int {
        candidates.filter { $0.state == "skipped" || $0.state == "canceled" }.count
    }

    public var isCancelled: Bool {
        stopReason == "canceled"
    }

    public var partialMessage: String {
        if completedCount == 0 {
            return "No candidate has completed yet; completed results are preserved when cancellation occurs."
        }
        return "\(completedCount) completed candidate result(s) recorded intact; \(skippedCount) remaining candidate(s) skipped. Partial trials are never corrupted."
    }

    /// Cooperative safe cancellation: completed results stay intact, remaining
    /// candidates are marked skipped, and outputs are never rewritten mid-write.
    public func requestCancel() {
        guard isRunning && !isCancelled else { return }
        isRunning = false
        stopReason = "canceled"
        for index in candidates.indices where candidates[index].state == "queued" || candidates[index].state == "running" {
            candidates[index].state = "skipped"
        }
    }

    public static func sample() -> CompareSweepModel {
        CompareSweepModel(
            candidates: [
                CompareSweepCandidateRow(id: "sweep-candidate-a", state: "completed", resultHashPrefix: "8f3a1c0be2d4"),
                CompareSweepCandidateRow(id: "sweep-candidate-b", state: "completed", resultHashPrefix: "44b91a0c7e12"),
                CompareSweepCandidateRow(id: "sweep-candidate-c", state: "queued", resultHashPrefix: nil)
            ],
            maxCandidates: 4,
            maxMemoryBytes: 2_147_483_648,
            maxWallTimeMilliseconds: 300_000,
            elapsedMilliseconds: 42_000,
            isRunning: true,
            stopReason: nil,
            preflightPassed: true,
            preflightPlanSummary: "M5·3 ResearchResourcePreflight passed: committed 18 MB, OS/UI headroom and Stop-path reserve preserved.",
            preflightBlockedReason: nil
        )
    }
}

public struct SweepMonitorView: View {
    @Environment(\.pipComparePromotionStore) private var liveStore
    @ObservedObject private var model: CompareSweepModel

    public init(model: CompareSweepModel = .sample()) {
        self.model = model
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let liveStore {
                    PipCompareLiveProgressPanel(store: liveStore)
                }
                header
                capsSection
                preflightSection
                progressSection
                candidateList
                cancelBar
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.sweep.root")
        .accessibilityLabel(
            Text("Isolated predict-only bounded sweep monitor. \(L4Isolation.badge). Explicit candidate, memory and wall-time caps with safe cooperative cancellation.")
        )
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("3 · Bounded sweeps & safe cancellation")
                .font(.system(size: 13, weight: .semibold))
            Text("Sweeps validate caps and M5·3 research preflight before any candidate starts; cancellation preserves completed results.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var capsSection: some View {
        HStack(spacing: 10) {
            capCard("Candidates", "\(model.completedCount) / \(model.maxCandidates)")
            capCard("Memory cap", "\(model.maxMemoryBytes) bytes")
            capCard("Wall-time cap", "\(model.elapsedMilliseconds) / \(model.maxWallTimeMilliseconds) ms")
        }
        .accessibilityIdentifier("compare.sweep.caps")
    }

    private func capCard(_ title: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.system(size: 9, weight: .semibold))
                .foregroundStyle(.secondary)
            Text(value)
                .font(.system(size: 11, design: .monospaced))
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("\(title): \(value)"))
    }

    private var preflightSection: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("M5·3 resource preflight")
                .font(.system(size: 11, weight: .semibold))
            if let passed = model.preflightPassed {
                Label(
                    passed ? "Preflight passed" : "Preflight blocked",
                    systemImage: passed ? "checkmark.shield" : "xmark.shield"
                )
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(passed ? Color.green : Color.red)
                .accessibilityIdentifier("compare.sweep.preflight")
                .accessibilityLabel(Text(passed ? "Research resource preflight passed" : "Research resource preflight blocked"))
            } else {
                Text("Preflight not run (synthetic worlds only; no model session memory plan).")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("compare.sweep.preflight")
            }
            Text(model.preflightPlanSummary)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let blocked = model.preflightBlockedReason {
                Text("Blocked: \(blocked)")
                    .font(.system(size: 10))
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("compare.sweep.blocked-reason")
            }
        }
    }

    private var progressSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            ProgressView(value: Double(model.completedCount), total: Double(max(1, model.candidates.count)))
                .accessibilityLabel(Text("Sweep progress"))
                .accessibilityValue(Text("\(model.completedCount) of \(model.candidates.count) candidates complete"))
            if let stop = model.stopReason {
                Label(
                    stop == "canceled" ? "Canceled safely · completed results kept" : "Stopped: \(stop)",
                    systemImage: stop == "canceled" ? "stop.circle" : "exclamationmark.triangle"
                )
                .font(.system(size: 10, weight: .medium))
                .foregroundStyle(stop == "canceled" ? Color.orange : Color.red)
                .accessibilityIdentifier("compare.sweep.stop-reason")
            }
            Text(model.partialMessage)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("compare.sweep.partial")
        }
    }

    private var candidateList: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Candidates")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.candidates) { candidate in
                HStack(spacing: 8) {
                    Image(systemName: candidateSymbol(candidate.state))
                        .foregroundStyle(candidateTint(candidate.state))
                        .accessibilityHidden(true)
                    Text(candidate.id)
                        .font(.system(size: 10, design: .monospaced))
                    Text(candidate.state)
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(candidateTint(candidate.state))
                    if let prefix = candidate.resultHashPrefix {
                        Text("result \(prefix)")
                            .font(.system(size: 10, design: .monospaced))
                            .foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.08)))
                .accessibilityElement(children: .combine)
                .accessibilityIdentifier("compare.sweep.candidate.\(candidate.id)")
                .accessibilityLabel(
                    Text("Candidate \(candidate.id): \(candidate.state)\(candidate.resultHashPrefix.map { ", result \($0)" } ?? "")")
                )
            }
        }
    }

    private var cancelBar: some View {
        HStack(spacing: 10) {
            Button("Cancel sweep") {
                model.requestCancel()
            }
            .keyboardShortcut(.cancelAction)
            .disabled(!model.isRunning || model.isCancelled)
            .help(
                model.isRunning && !model.isCancelled
                    ? "Cooperatives cancellation stops after the active candidate and keeps completed results intact."
                    : "No running sweep to cancel."
            )
            .accessibilityIdentifier("compare.sweep.cancel")
            .accessibilityLabel(Text("Cancel sweep safely"))
            .accessibilityHint(Text("Completed candidate results remain recorded; remaining candidates are skipped."))
            Spacer()
        }
    }

    private func candidateSymbol(_ state: String) -> String {
        switch state {
        case "completed": return "checkmark.circle"
        case "running": return "arrow.triangle.2.circlepath"
        case "skipped", "canceled": return "minus.circle"
        default: return "circle"
        }
    }

    private func candidateTint(_ state: String) -> Color {
        switch state {
        case "completed": return .green
        case "running": return .accentColor
        case "skipped", "canceled": return .orange
        default: return .secondary
        }
    }
}

struct CompareSweepMonitorView_Previews: PreviewProvider {
    static var previews: some View {
        SweepMonitorView()
    }
}
