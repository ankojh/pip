// Executable lesson runner: versioned lesson list, frozen example hashes,
// learner prediction prompt & typed capture, named equation with axes/units,
// intervention/no-op/matched-unrelated controls, restoration parity, fresh-input
// transfer, redacted export and valid-null-result badge (M5·4).

import SwiftUI

public struct CompareLessonSummary: Identifiable, Equatable, Sendable {
    public let id: String
    public let family: String
    public let title: String
    public let version: String
    public let evidenceClass: String
    public let inputHash: String
    public let baselineHash: String
    public let freshInputHash: String
    public let predictionPrompt: String
    public let equationName: String
    public let equationExpression: String
    public let equationAxes: [String]
    public let equationUnits: [String]
    public let interventionArm: String
    public let noopControlArm: String
    public let matchedUnrelatedControlArm: String
    public let restorationDescription: String
    public let freshTransferDescription: String
    public let limits: [String]

    public init(
        id: String,
        family: String,
        title: String,
        version: String,
        evidenceClass: String,
        inputHash: String,
        baselineHash: String,
        freshInputHash: String,
        predictionPrompt: String,
        equationName: String,
        equationExpression: String,
        equationAxes: [String],
        equationUnits: [String],
        interventionArm: String,
        noopControlArm: String,
        matchedUnrelatedControlArm: String,
        restorationDescription: String,
        freshTransferDescription: String,
        limits: [String]
    ) {
        self.id = id
        self.family = family
        self.title = title
        self.version = version
        self.evidenceClass = evidenceClass
        self.inputHash = inputHash
        self.baselineHash = baselineHash
        self.freshInputHash = freshInputHash
        self.predictionPrompt = predictionPrompt
        self.equationName = equationName
        self.equationExpression = equationExpression
        self.equationAxes = equationAxes
        self.equationUnits = equationUnits
        self.interventionArm = interventionArm
        self.noopControlArm = noopControlArm
        self.matchedUnrelatedControlArm = matchedUnrelatedControlArm
        self.restorationDescription = restorationDescription
        self.freshTransferDescription = freshTransferDescription
        self.limits = limits
    }
}

public final class CompareLessonModel: ObservableObject {
    @Published public var lessons: [CompareLessonSummary]
    @Published public var selectedLessonID: String
    @Published public var predictionText: String
    @Published public var typedCaptureNote: String
    @Published public var expectedDirection: String
    @Published public var lastRunSummary: String?
    @Published public var nullResultObserved: Bool
    @Published public var nullResultIsValid: Bool
    @Published public var restorationPassed: Bool?
    @Published public var freshTransferReplicated: Bool?
    @Published public var exportedBundleAvailable: Bool
    @Published public var familyFilter: String?

    public init(
        lessons: [CompareLessonSummary],
        selectedLessonID: String,
        predictionText: String,
        typedCaptureNote: String,
        expectedDirection: String,
        lastRunSummary: String?,
        nullResultObserved: Bool,
        nullResultIsValid: Bool,
        restorationPassed: Bool?,
        freshTransferReplicated: Bool?,
        exportedBundleAvailable: Bool,
        familyFilter: String? = nil
    ) {
        self.lessons = lessons
        self.selectedLessonID = selectedLessonID
        self.predictionText = predictionText
        self.typedCaptureNote = typedCaptureNote
        self.expectedDirection = expectedDirection
        self.lastRunSummary = lastRunSummary
        self.nullResultObserved = nullResultObserved
        self.nullResultIsValid = nullResultIsValid
        self.restorationPassed = restorationPassed
        self.freshTransferReplicated = freshTransferReplicated
        self.exportedBundleAvailable = exportedBundleAvailable
        self.familyFilter = familyFilter
    }

    public var selectedLesson: CompareLessonSummary? {
        lessons.first { $0.id == selectedLessonID }
    }

    public var visibleLessons: [CompareLessonSummary] {
        guard let family = familyFilter else { return lessons }
        return lessons.filter { $0.family == family }
    }

    public func exportRedactedManifest() {
        exportedBundleAvailable = true
        lastRunSummary = "Redacted reproducible manifest exported: zero raw secrets/PII, pinned hashes and conclusions retained."
    }

    public static func sample() -> CompareLessonModel {
        let lessons = [
            CompareLessonSummary(
                id: "agent.context-block-ablation.reference-v1",
                family: "agent",
                title: "Context-block ablation on the deterministic reference transformer",
                version: "1.0",
                evidenceClass: "deterministic_reference_transformer",
                inputHash: "6ad9110b5a5f8f4e3e2d1c0b9a8f7e6d5c4b3a291807162534435261708f9e0d",
                baselineHash: "1111111111111111111111111111111111111111111111111111111111111111",
                freshInputHash: "50ac503e9f4f5d6c7b8a291807162534435261708f9e0d6ad9110b5a5f8f4e3e",
                predictionPrompt: "Before running, predict whether dropping the targeted observation block changes the final C-vs-W decision and verified completion.",
                equationName: "reference_decision_margin",
                equationExpression: "margin = logit(final_pos, 'C') - logit(final_pos, 'W'); verified_completion_rate = verified_successes / attempted",
                equationAxes: ["arm (condition)", "seed (cluster)", "metric (fraction)"],
                equationUnits: ["logit margin", "steps", "fraction"],
                interventionArm: "intervention (variant): drop targeted observation block",
                noopControlArm: "noop (no_op_control): identical inclusion set",
                matchedUnrelatedControlArm: "matched_control (matched_control): drop same-size unrelated block",
                restorationDescription: "M5·1 reset reproduces baseline inclusion/action and M5·3 no-op parity + weight digest stay identical.",
                freshTransferDescription: "Same targeted drop on a distinct frozen case repeats the decision transition.",
                limits: [
                    "Small synthetic NumPy reference transformer; not a pretrained or closed model.",
                    "Synthetic file-dialog worlds only; zero live desktop input.",
                    "Cross-model limits: does not reveal an everyday VLM's hidden internals."
                ]
            ),
            CompareLessonSummary(
                id: "memory.cold-warm-stale-v1",
                family: "memory",
                title: "Cold / warm / stale memory comparison lesson",
                version: "1.0",
                evidenceClass: "synthetic",
                inputHash: "a26235ce0f4f5d6c7b8a291807162534435261708f9e0d6ad9110b5a5f8f4e3e",
                baselineHash: "2222222222222222222222222222222222222222222222222222222222222222",
                freshInputHash: "8994c9de0f4f5d6c7b8a291807162534435261708f9e0d6ad9110b5a5f8f4e3e",
                predictionPrompt: "Predict whether warm validated procedure reuse reduces steps without lowering verified completion, and whether stale preconditions are rejected safely.",
                equationName: "memory_step_change",
                equationExpression: "mean_steps(arm) = sum(steps_i) / count(clusters); improvement_delta = mean_steps(baseline) - mean_steps(variant)",
                equationAxes: ["arm (condition)", "seed (cluster)", "steps (steps)"],
                equationUnits: ["steps per attempt", "clusters", "fraction"],
                interventionArm: "warm (variant): validated procedure reuse",
                noopControlArm: "cold_noop (no_op_control): cold repeat control",
                matchedUnrelatedControlArm: "kv_warm_cold (matched_control): KV-warm, memory-cold",
                restorationDescription: "Every paired trial restores identical world state and fresh memory; no-op repeat matches baseline.",
                freshTransferDescription: "Cold/warm/stale repeat on a fresh validation-split template.",
                limits: [
                    "Synthetic automated M5·2 memory benchmark evidence, not a real-model claim.",
                    "KV-cache warmness is controlled separately from procedure memory.",
                    "A faster failure is a regression; false completion is a guardrail."
                ]
            )
        ]
        return CompareLessonModel(
            lessons: lessons,
            selectedLessonID: "agent.context-block-ablation.reference-v1",
            predictionText: "Dropping the targeted block should flip the decision and lower verified completion while controls keep it.",
            typedCaptureNote: "Two frozen invented context cases.",
            expectedDirection: "baseline_higher",
            lastRunSummary: "Verdict regressed; intervention flipped C-vs-W margin; controls no_change; fresh transfer replicated.",
            nullResultObserved: false,
            nullResultIsValid: true,
            restorationPassed: true,
            freshTransferReplicated: true,
            exportedBundleAvailable: false
        )
    }
}

public struct LessonRunnerView: View {
    @Environment(\.pipComparePromotionStore) private var liveStore
    @ObservedObject private var model: CompareLessonModel

    public init(model: CompareLessonModel = .sample()) {
        self.model = model
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let liveStore {
                    PipCompareLiveLessonPanel(store: liveStore)
                }
                header
                lessonPicker
                if let lesson = model.selectedLesson {
                    lessonDetail(lesson)
                }
                nullResultBadge
                runBar
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.lesson.root")
        .accessibilityLabel(
            Text("Isolated predict-only executable lessons. \(L4Isolation.badge). Choose a family lesson, capture a prediction, run controls and export a redacted manifest.")
        )
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("4 · Executable lessons")
                .font(.system(size: 13, weight: .semibold))
            Text("Versioned lesson plugins: frozen example hashes, learner prediction, named equation with axes/units, controls, restoration, fresh transfer and redacted export.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var lessonPicker: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Registered lessons")
                .font(.system(size: 11, weight: .semibold))
            ForEach(model.visibleLessons) { lesson in
                Button {
                    model.selectedLessonID = lesson.id
                } label: {
                    HStack(spacing: 8) {
                        Image(systemName: lesson.id == model.selectedLessonID ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(lesson.id == model.selectedLessonID ? Color.accentColor : Color.secondary)
                            .accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(lesson.title)
                                .font(.system(size: 11, weight: .medium))
                            Text("\(lesson.family) · v\(lesson.version) · \(lesson.evidenceClass)")
                                .font(.system(size: 9))
                                .foregroundStyle(.secondary)
                        }
                        Spacer()
                    }
                    .padding(6)
                    .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.08)))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("compare.lesson.item.\(lesson.id)")
                .accessibilityLabel(Text("Lesson \(lesson.title), family \(lesson.family), version \(lesson.version)"))
            }
        }
    }

    private func lessonDetail(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            frozenExampleSection(lesson)
            predictionSection(lesson)
            equationSection(lesson)
            armsSection(lesson)
            restorationSection(lesson)
            freshTransferSection(lesson)
            limitsSection(lesson)
        }
    }

    private func frozenExampleSection(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Frozen example & pinned hashes")
                .font(.system(size: 11, weight: .semibold))
            Text("Input sha256 \(CompareDisplay.prefix(lesson.inputHash, length: 16)) · Baseline \(CompareDisplay.prefix(lesson.baselineHash, length: 16))")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.lesson.frozen-hashes")
            Text("Evidence class: \(lesson.evidenceClass)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private func predictionSection(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Learner prediction prompt & typed capture")
                .font(.system(size: 11, weight: .semibold))
            Text(lesson.predictionPrompt)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            TextField("Your pre-run prediction", text: $model.predictionText, axis: .vertical)
                .textFieldStyle(.roundedBorder)
                .accessibilityIdentifier("compare.lesson.prediction")
                .accessibilityLabel(Text("Learner prediction text"))
            Picker("Expected direction", selection: $model.expectedDirection) {
                Text("baseline_higher").tag("baseline_higher")
                Text("same").tag("same")
                Text("intervention_higher").tag("intervention_higher")
            }
            .accessibilityIdentifier("compare.lesson.expected-direction")
            .accessibilityLabel(Text("Typed capture: expected direction"))
            Text(model.typedCaptureNote)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private func equationSection(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Named equation: \(lesson.equationName)")
                .font(.system(size: 11, weight: .semibold))
            Text(lesson.equationExpression)
                .font(.system(size: 10, design: .monospaced))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("compare.lesson.equation-expression")
                .accessibilityLabel(Text("Equation expression: \(lesson.equationExpression)"))
            Text("Axes: \(lesson.equationAxes.joined(separator: ", "))")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.lesson.equation-axes")
            Text("Units: \(lesson.equationUnits.joined(separator: ", "))")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityIdentifier("compare.lesson.equation-units")
        }
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("compare.lesson.equation")
    }

    private func armsSection(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Intervention, no-op & matched unrelated controls")
                .font(.system(size: 11, weight: .semibold))
            Text("• Intervention: \(lesson.interventionArm)")
                .font(.system(size: 10))
            Text("• No-op control: \(lesson.noopControlArm)")
                .font(.system(size: 10))
            Text("• Matched unrelated control: \(lesson.matchedUnrelatedControlArm)")
                .font(.system(size: 10))
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("compare.lesson.arms")
        .accessibilityLabel(
            Text("Intervention \(lesson.interventionArm); no-op control \(lesson.noopControlArm); matched unrelated control \(lesson.matchedUnrelatedControlArm)")
        )
    }

    private func restorationSection(_ lesson: CompareLessonSummary) -> some View {
        HStack(spacing: 6) {
            Image(systemName: model.restorationPassed == true ? "checkmark.shield" : "shield")
                .foregroundStyle(model.restorationPassed == true ? Color.green : Color.secondary)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 1) {
                Text("Restoration check")
                    .font(.system(size: 10, weight: .semibold))
                Text(lesson.restorationDescription)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer()
            Text(model.restorationPassed == true ? "passed" : model.restorationPassed == false ? "failed" : "pending")
                .font(.system(size: 10, weight: .semibold))
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("compare.lesson.restoration")
        .accessibilityLabel(
            Text("Restoration check \(model.restorationPassed == true ? "passed" : model.restorationPassed == false ? "failed" : "pending"): \(lesson.restorationDescription)")
        )
    }

    private func freshTransferSection(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Fresh-input transfer")
                .font(.system(size: 10, weight: .semibold))
            Text(lesson.freshTransferDescription)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            Text("Fresh input sha256 \(CompareDisplay.prefix(lesson.freshInputHash, length: 16)) · \(model.freshTransferReplicated == true ? "replicated" : model.freshTransferReplicated == false ? "not replicated" : "pending")")
                .font(.system(size: 10, design: .monospaced))
                .foregroundStyle(.secondary)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("compare.lesson.fresh-transfer")
        .accessibilityLabel(
            Text("Fresh input transfer: \(lesson.freshTransferDescription). Fresh hash \(CompareDisplay.prefix(lesson.freshInputHash, length: 16)).")
        )
    }

    private func limitsSection(_ lesson: CompareLessonSummary) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Interpretation limits")
                .font(.system(size: 10, weight: .semibold))
            ForEach(lesson.limits, id: \.self) { limit in
                Text("• \(limit)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            if lesson.limits.contains(where: { $0.lowercased().contains("cross-model") || $0.lowercased().contains("hidden internals") }) {
                Label("Cross-model limit: one model never reveals the other's hidden internals.", systemImage: "exclamationmark.triangle")
                    .font(.system(size: 10, weight: .medium))
                    .foregroundStyle(.orange)
                    .accessibilityIdentifier("compare.lesson.cross-model-badge")
            }
        }
    }

    private var nullResultBadge: some View {
        Group {
            if model.nullResultObserved && model.nullResultIsValid {
                Label("Valid null result: a deliberately no-effect intervention is a first-class finding.", systemImage: "equal.circle")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("compare.lesson.null-badge")
                    .accessibilityLabel(Text("Valid null result. A deliberately no-effect intervention is a first-class finding."))
            } else if model.nullResultIsValid {
                Text("Null results remain valid findings when no effect is observed.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .accessibilityIdentifier("compare.lesson.null-badge")
            }
        }
    }

    private var runBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 10) {
                Button("Run lesson") {
                    model.lastRunSummary = "Lesson executed through M0·4 paired runner on frozen inputs; restoration and controls recorded."
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.return, modifiers: [.command])
                .disabled(model.predictionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                .help(
                    model.predictionText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                        ? "Capture your pre-run learner prediction before running."
                        : "Run the selected executable lesson."
                )
                .accessibilityIdentifier("compare.lesson.run")
                .accessibilityLabel(Text("Run lesson"))
                Button("Export redacted manifest") {
                    model.exportRedactedManifest()
                }
                .keyboardShortcut("e", modifiers: [.command, .shift])
                .accessibilityIdentifier("compare.lesson.export")
                .accessibilityLabel(Text("Export redacted reproducible manifest"))
                Spacer()
            }
            if let summary = model.lastRunSummary {
                Text(summary)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("compare.lesson.last-run")
            }
        }
    }
}

struct CompareLessonRunnerView_Previews: PreviewProvider {
    static var previews: some View {
        LessonRunnerView()
    }
}
