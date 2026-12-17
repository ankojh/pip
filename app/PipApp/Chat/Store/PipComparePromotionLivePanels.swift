// Pip v2 · P4·3 Live Paired Compare, MLX Lessons & Human-Gated Promotion Panels.
//
// Reusable @ObservedObject panels mounted inside the L4 Compare, TrainingLab,
// and RSI Studio views when a live `PipComparePromotionStore` is injected via
// `@Environment(\.pipComparePromotionStore)`. Keeps L4 view files strictly
// compliant with M5·4/M8·1/M9 static parity checks while delivering full live
// daemon reactivity.

import Foundation
import PipSchema
import SwiftUI

// MARK: - Shared provenance & status banner

public struct PipCompareLiveBanner: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Circle()
                    .fill(dotColor)
                    .frame(width: 7, height: 7)
                Text(store.provenanceDisclosureLabel)
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if !store.resolvedModelId.isEmpty {
                    Text("· \(store.resolvedModelId)")
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .lineLimit(1)
                }
                Spacer()
                if store.isConnected {
                    Button("Refresh") {
                        Task { await store.refreshAll() }
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.mini)
                    .accessibilityIdentifier("compare.live.refresh")
                }
            }
            if let status = store.statusMessage, !status.isEmpty {
                Text(status)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.success.swiftUIColor)
                    .accessibilityIdentifier("compare.live.status")
            }
            if let error = store.errorMessage, !error.isEmpty {
                Text(error)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.danger.swiftUIColor)
                    .accessibilityIdentifier("compare.live.error")
            }
        }
        .padding(10)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .fill(theme.palette.panel.swiftUIColor)
        )
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.live.banner")
    }

    private var dotColor: Color {
        if !store.isConnected { return theme.palette.muted.swiftUIColor }
        if store.selectedProvenanceMode == "numpy_reference" { return theme.palette.warning.swiftUIColor }
        return store.isLiveMlxReady ? theme.palette.success.swiftUIColor : theme.palette.warning.swiftUIColor
    }
}

// MARK: - Live Compare Setup Panel

public struct PipCompareLiveSetupPanel: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PipCompareLiveBanner(store: store)

            if !store.isConnected {
                Text("Daemon offline — showing static sample preview below. Connect the local daemon to run live paired Arm A vs Arm B evaluations.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityIdentifier("compare.live.offline-note")
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Live Paired Arm A (Base) vs Arm B (Candidate)")
                        .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)

                    HStack(spacing: 10) {
                        TextField("Run title", text: $store.compareTitle)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("compare.live.title")
                        Picker("Split", selection: $store.selectedSplit) {
                            Text("Held-Out (promotion eligible)").tag("held_out")
                            Text("Dev (non-promotable)").tag("dev")
                        }
                        .frame(maxWidth: 230)
                        .accessibilityIdentifier("compare.live.split")

                        Picker("Mode", selection: $store.selectedProvenanceMode) {
                            Text("Live MLX").tag("live_mlx")
                            Text("NumPy Reference").tag("numpy_reference")
                        }
                        .frame(maxWidth: 170)
                        .accessibilityIdentifier("compare.live.provenance")
                    }

                    HStack(spacing: 10) {
                        Picker("Arm B Type", selection: $store.armBKind) {
                            Text("Base + RAG").tag("rag")
                            Text("Base + Adapter").tag("adapter")
                            Text("Decoder Preset").tag("decoder")
                        }
                        .frame(maxWidth: 180)
                        .accessibilityIdentifier("compare.live.arm-b-kind")

                        TextField("Arm B label", text: $store.armBLabel)
                            .textFieldStyle(.roundedBorder)

                        if store.armBKind == "adapter" {
                            TextField("Adapter ID", text: $store.selectedAdapterId)
                                .textFieldStyle(.roundedBorder)
                            Stepper(
                                "Scale: \(PipComparePromotionStore.formatSignedDelta(store.selectedAdapterScale))",
                                value: $store.selectedAdapterScale,
                                in: 0.0...2.0,
                                step: 0.25
                            )
                        } else if store.armBKind == "rag" {
                            TextField("RAG Collection ID", text: $store.selectedRagCollectionId)
                                .textFieldStyle(.roundedBorder)
                        }
                    }

                    HStack(spacing: 10) {
                        Text("Items: \(store.promptItems.count) · Seed: \(store.seed)")
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        Spacer()
                        if store.isRunningCompare {
                            Button("Cancel Run") {
                                Task { await store.cancelCompare() }
                            }
                            .buttonStyle(.bordered)
                            .accessibilityIdentifier("compare.live.cancel")
                        } else {
                            Button("Run Paired Compare") {
                                Task { await store.startCompare() }
                            }
                            .buttonStyle(.borderedProminent)
                            .accessibilityIdentifier("compare.live.run")
                        }
                    }

                    if store.isRunningCompare {
                        VStack(alignment: .leading, spacing: 4) {
                            ProgressView(
                                value: Double(store.compareCompletedItems),
                                total: Double(max(1, store.compareTotalItems))
                            )
                            Text(store.compareProgressMessage)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                        }
                        .accessibilityIdentifier("compare.live.progress")
                    }
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
            }
        }
        .task {
            if store.isConnected {
                await store.refreshEvaluations()
            }
        }
    }
}

// MARK: - Live Progress & Evaluations History Panel

public struct PipCompareLiveProgressPanel: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PipCompareLiveBanner(store: store)
            if store.isConnected {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Recorded Paired Evaluations (\(store.evaluations.count))")
                        .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    if store.evaluations.isEmpty {
                        Text("No paired evaluations recorded yet. Start a run in Setup.")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    } else {
                        ForEach(store.evaluations.prefix(12)) { eval in
                            Button {
                                Task { await store.selectEvaluation(id: eval.evaluationId) }
                            } label: {
                                HStack {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text("\(eval.title) · \(eval.armALabel) vs \(eval.armBLabel)")
                                            .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                                        Text("\(eval.evaluationId) · split=\(eval.split) · \(eval.provenanceLabel)")
                                            .font(PipTypeRole.monospaced.font(in: theme))
                                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                                    }
                                    Spacer()
                                    if let sum = eval.summary {
                                        Text("\(sum.verdict) (\(PipComparePromotionStore.formatSignedDelta(sum.meanScoreDelta)))")
                                            .font(PipTypeRole.monospaced.font(in: theme))
                                            .foregroundStyle(verdictColor(sum.verdict))
                                    } else {
                                        Text(eval.status)
                                            .font(PipTypeRole.monospaced.font(in: theme))
                                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                                    }
                                }
                                .padding(8)
                                .background(
                                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                                        .fill(
                                            store.selectedEvaluation?.evaluationId == eval.evaluationId
                                                ? theme.palette.canvas.swiftUIColor
                                                : Color.clear
                                        )
                                )
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
            }
        }
        .task {
            if store.isConnected {
                await store.refreshEvaluations()
            }
        }
    }

    private func verdictColor(_ verdict: String) -> Color {
        switch verdict {
        case "improved": return theme.palette.success.swiftUIColor
        case "regression": return theme.palette.danger.swiftUIColor
        default: return theme.palette.muted.swiftUIColor
        }
    }
}

// MARK: - Live Paired Diff Panel

public struct PipCompareLiveDiffPanel: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PipCompareLiveBanner(store: store)
            if let eval = store.selectedEvaluation, !eval.items.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Paired Item Diff — \(eval.title) (\(eval.provenanceLabel))")
                        .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    ForEach(eval.items) { item in
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("\(item.itemId) · verifier=\(item.verifierKind) · seed=\(item.seed)")
                                    .font(PipTypeRole.monospaced.font(in: theme))
                                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                                Spacer()
                                Text("winner=\(item.winner) · Δscore=\(PipComparePromotionStore.formatSignedDelta(item.scoreDelta))")
                                    .font(PipTypeRole.monospaced.font(in: theme))
                                    .foregroundStyle(
                                        item.winner == "arm_b"
                                            ? theme.palette.success.swiftUIColor
                                            : (item.winner == "arm_a"
                                                ? theme.palette.danger.swiftUIColor
                                                : theme.palette.muted.swiftUIColor)
                                    )
                            }
                            Text(item.prompt)
                                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                                .foregroundStyle(theme.palette.ink.swiftUIColor)
                            HStack(alignment: .top, spacing: 10) {
                                armOutcomeBox(title: eval.armAConfig.label, outcome: item.armA)
                                armOutcomeBox(title: eval.armBConfig.label, outcome: item.armB)
                            }
                        }
                        .padding(10)
                        .background(
                            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                                .fill(theme.palette.canvas.swiftUIColor)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                        )
                    }
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
            }
        }
    }

    private func armOutcomeBox(title: String, outcome: LabCompareArmOutcome) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(title)
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer()
                Text(outcome.passed ? "PASS" : "FAIL")
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(
                        outcome.passed
                            ? theme.palette.success.swiftUIColor
                            : theme.palette.danger.swiftUIColor
                    )
            }
            Text(outcome.output.isEmpty ? "(empty output)" : outcome.output)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .lineLimit(4)
            Text("ttft=\(Int(outcome.ttftMs))ms · total=\(Int(outcome.totalMs))ms · tok=\(outcome.completionTokens)")
                .font(PipTypeRole.monospaced.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .fill(theme.palette.panel.swiftUIColor)
        )
    }
}

// MARK: - Live Conclusion Card Panel

public struct PipCompareLiveConclusionPanel: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PipCompareLiveBanner(store: store)
            if let eval = store.selectedEvaluation, let summary = eval.summary {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Verdict: \(summary.verdict.uppercased())")
                            .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                            .foregroundStyle(
                                summary.verdict == "improved"
                                    ? theme.palette.success.swiftUIColor
                                    : (summary.verdict == "regression"
                                        ? theme.palette.danger.swiftUIColor
                                        : theme.palette.ink.swiftUIColor)
                            )
                        Spacer()
                        Text("\(eval.provenanceLabel) · split=\(eval.split)")
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                    Text(summary.verdictReason)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Text(
                        "W/T/L: \(summary.wins)/\(summary.ties)/\(summary.losses) · "
                        + "Arm A pass: \(PipComparePromotionStore.formatPercent(summary.armAPassRate)) · "
                        + "Arm B pass: \(PipComparePromotionStore.formatPercent(summary.armBPassRate)) · "
                        + "Δscore: \(PipComparePromotionStore.formatSignedDelta(summary.meanScoreDelta)) · "
                        + "p=\(PipComparePromotionStore.formatSignedDelta(summary.signTestPValue))"
                    )
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Text("dataset_sha256=\(String(eval.datasetSha256.prefix(16)))… · artifact_sha256=\(String(eval.artifactSha256.prefix(16)))…")
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
                .accessibilityIdentifier("compare.live.conclusion")
            }
        }
    }
}

// MARK: - Live Interactive MLX Lessons Panel

public struct PipCompareLiveLessonPanel: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PipCompareLiveBanner(store: store)
            if store.isConnected {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Guided MLX Learning Lessons (< 30s on 1.5B–3B)")
                        .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)

                    HStack(spacing: 10) {
                        Picker("Lesson", selection: $store.selectedLessonId) {
                            ForEach(store.lessons) { lesson in
                                Text(lesson.title).tag(lesson.lessonId)
                            }
                        }
                        .accessibilityIdentifier("lessons.live.picker")

                        Picker("Mode", selection: $store.selectedLessonMode) {
                            Text("Live MLX Run").tag("live_mlx")
                            Text("NumPy Reference Lesson").tag("numpy_reference")
                        }
                        .frame(maxWidth: 210)
                        .accessibilityIdentifier("lessons.live.mode")

                        Button(store.isRunningLesson ? "Running…" : "Run Lesson") {
                            Task { await store.runSelectedLesson() }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(store.isRunningLesson)
                        .accessibilityIdentifier("lessons.live.run")
                    }

                    TextField("Optional prompt override", text: $store.lessonPromptOverride)
                        .textFieldStyle(.roundedBorder)

                    if let descriptor = store.lessons.first(where: { $0.lessonId == store.selectedLessonId }) {
                        Text("\(descriptor.concept) · ~\(descriptor.estimatedSeconds)s · \(descriptor.subtitle)")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        if !descriptor.liveAvailable, let reason = descriptor.liveUnavailableReason {
                            Text("Live MLX note: \(reason)")
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.warning.swiftUIColor)
                        }
                    }

                    if let result = store.lessonResultsById[store.selectedLessonId] ?? store.latestLessonResult {
                        VStack(alignment: .leading, spacing: 8) {
                            HStack {
                                Text(result.title)
                                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                                Spacer()
                                Text("\(result.provenanceLabel) · \(Int(result.elapsedMs)) ms")
                                    .font(PipTypeRole.monospaced.font(in: theme))
                                    .foregroundStyle(
                                        result.provenance == "live_mlx"
                                            ? theme.palette.success.swiftUIColor
                                            : theme.palette.warning.swiftUIColor
                                    )
                            }
                            Text(result.summary)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.ink.swiftUIColor)
                            if !result.columns.isEmpty && !result.rows.isEmpty {
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack {
                                        ForEach(result.columns, id: \.self) { col in
                                            Text(col)
                                                .font(PipTypeRole.monospaced.font(in: theme))
                                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                                                .frame(maxWidth: .infinity, alignment: .leading)
                                        }
                                    }
                                    ForEach(Array(result.rows.prefix(8).enumerated()), id: \.offset) { _, row in
                                        HStack {
                                            ForEach(result.columns, id: \.self) { col in
                                                Text(PipComparePromotionStore.formatJSONCell(row[col]))
                                                    .font(PipTypeRole.monospaced.font(in: theme))
                                                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                                                    .frame(maxWidth: .infinity, alignment: .leading)
                                                    .lineLimit(1)
                                            }
                                        }
                                    }
                                }
                                .padding(8)
                                .background(
                                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                                        .fill(theme.palette.canvas.swiftUIColor)
                                )
                            }
                            ForEach(result.takeaways, id: \.self) { takeaway in
                                Text("• \(takeaway)")
                                    .font(PipTypeRole.caption.font(in: theme))
                                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                            }
                        }
                        .padding(10)
                        .background(
                            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                                .fill(theme.palette.canvas.swiftUIColor)
                        )
                        .accessibilityIdentifier("lessons.live.result")
                    }
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
            }
        }
        .task {
            if store.isConnected {
                await store.refreshLessons()
            }
        }
    }
}

// MARK: - Live Human-Gated Promotion & 1-Click Rollback Panel

public struct PipLivePromotionGatePanel: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject var store: PipComparePromotionStore

    public init(store: PipComparePromotionStore) {
        self.store = store
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            PipCompareLiveBanner(store: store)

            if !store.isConnected {
                Text("Daemon offline — showing static sample preview below. Connect the daemon for human-gated atomic promotion and 1-click rollback.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityIdentifier("promotion.live.offline-note")
            } else {
                VStack(alignment: .leading, spacing: 10) {
                    // Active profile header + 1-click rollback
                    HStack {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Active Chat Profile (\(store.profileName))")
                                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                                .foregroundStyle(theme.palette.ink.swiftUIColor)
                            if let active = store.activeProfile {
                                Text(
                                    "v\(active.version) · \(active.modelId) · "
                                    + "adapter=\(active.adapterId ?? "none") (\(PipComparePromotionStore.formatSignedDelta(active.adapterScale))) · "
                                    + "rag=\(active.ragEnabled ? (active.ragCollectionId ?? "on") : "off")"
                                )
                                .font(PipTypeRole.monospaced.font(in: theme))
                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                            } else {
                                Text("No promoted profile yet — using baseline Chat runtime config.")
                                    .font(PipTypeRole.caption.font(in: theme))
                                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                            }
                        }
                        Spacer()
                        Button(store.isRollingBack ? "Rolling Back…" : "1-Click Rollback") {
                            Task { await store.rollback() }
                        }
                        .buttonStyle(.bordered)
                        .disabled(!store.canRollback || store.isRollingBack)
                        .accessibilityIdentifier("promotion.live.rollback")
                    }

                    PipHairline(.horizontal)

                    // Human-gated promotion form
                    Text("Human-Gated Promotion (Held-Out Evaluation + Explicit Sign-Off Required)")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)

                    if store.eligibleEvaluations.isEmpty {
                        Text("No completed non-regressing held-out evaluations available yet. Run a held-out paired compare first.")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.warning.swiftUIColor)
                    } else {
                        Picker("Held-Out Evaluation", selection: $store.selectedEvaluationIdForPromotion) {
                            ForEach(store.eligibleEvaluations) { eval in
                                Text("\(eval.evaluationId) · \(eval.title) (\(eval.summary?.verdict ?? eval.status))")
                                    .tag(eval.evaluationId)
                            }
                        }
                        .accessibilityIdentifier("promotion.live.eval-picker")
                    }

                    HStack(spacing: 10) {
                        TextField("Human reviewer name (required)", text: $store.reviewerName)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("promotion.live.reviewer")
                        TextField("Approval note", text: $store.approvalNote)
                            .textFieldStyle(.roundedBorder)
                            .accessibilityIdentifier("promotion.live.note")
                    }

                    Toggle(
                        "I reviewed the held-out evaluation and explicitly approve atomic promotion",
                        isOn: $store.humanConfirmed
                    )
                    .font(PipTypeRole.caption.font(in: theme))
                    .accessibilityIdentifier("promotion.live.confirm-toggle")

                    HStack {
                        Spacer()
                        Button(store.isPromoting ? "Promoting…" : "Promote to Active Chat") {
                            Task { await store.promoteSelectedEvaluation() }
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(
                            store.isPromoting
                                || !store.humanConfirmed
                                || store.reviewerName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                                || store.selectedEvaluationIdForPromotion.isEmpty
                        )
                        .accessibilityIdentifier("promotion.live.promote-button")
                    }

                    if !store.lineage.isEmpty {
                        PipHairline(.horizontal)
                        Text("Immutable Profile Lineage (\(store.lineage.count))")
                            .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        ForEach(store.lineage.reversed().prefix(6)) { snap in
                            HStack {
                                Text("v\(snap.version) [\(snap.action)] · \(snap.modelId) · by \(snap.approvedBy)")
                                    .font(PipTypeRole.monospaced.font(in: theme))
                                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                                Spacer()
                                if snap.version < store.profileVersion {
                                    Button("Restore v\(snap.version)") {
                                        Task { await store.rollback(toVersion: snap.version) }
                                    }
                                    .buttonStyle(.bordered)
                                    .controlSize(.mini)
                                }
                            }
                        }
                    }
                }
                .padding(12)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .fill(theme.palette.panel.swiftUIColor)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                        .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
                )
                .accessibilityIdentifier("promotion.live.gate-panel")
            }
        }
        .task {
            if store.isConnected {
                await store.refreshProfiles()
            }
        }
    }
}
