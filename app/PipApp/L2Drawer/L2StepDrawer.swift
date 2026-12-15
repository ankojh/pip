// L2 Step & Run Drawer (PLAN §02 L2, §05 Recording depth and evidence honesty).
//
// The drawer is a clean step timeline plus one selected step. Closing and reopening
// it preserves the selected step, image layer and pause state because those live in
// `PipShellState`, not in the view's lifetime.
//
// Evidence honesty rules implemented here:
// * a retained artifact is named by id/hash; no placeholder is mistaken for pixels;
// * `pruned`, `redacted_by_policy`, `not_exposed` and `missing_artifact` each show an
//   explicit explanation and never imply discarded raw pixels can be recovered;
// * reasoning is provenance-tagged (`native_thinking`, `prompted_cot`,
//   `human_edited`, `provider_summarized`, `redacted_by_provider`) and a provider
//   summary is never written into the raw field;
// * recording depth applies to future steps only and is reached from the L2 status
//   bar, never from a sixth L1 quick row.

import Foundation
import PipSchema
import SwiftUI

// MARK: - Recording depth

public enum PipRecordingDepth: String, Codable, CaseIterable, Identifiable {
    case minimal
    case inspect
    case deep

    public var id: String { rawValue }

    public var displayName: String {
        rawValue.capitalized
    }

    public var detail: String {
        switch self {
        case .minimal:
            return "Timings, redacted action summaries, settings and outcomes. Transient frames are discarded after verification."
        case .inspect:
            return "Masked captures, context, reasoning traces, proposals and diffs, while artifacts remain on disk."
        case .deep:
            return "Selected steps with logprobs, KV stats and activation captures under hard byte and memory caps."
        }
    }

    public static let futureOnlyNote =
        "Changing recording depth affects future steps only. Evidence already discarded cannot be reconstructed."
}

// MARK: - Image layers

public enum L2ImageLayer: String, Codable, CaseIterable, Identifiable {
    case raw
    case masked
    case modelInput = "model_input"
    case annotated

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .raw: return "Raw"
        case .masked: return "Masked"
        case .modelInput: return "Model Input"
        case .annotated: return "Annotated"
        }
    }
}

// MARK: - Evidence

public enum L2EvidenceState: Equatable {
    case retained(artifactId: String, sha256: String?)
    case unavailable(AbsentReason)

    public var isRetained: Bool {
        if case .retained = self { return true }
        return false
    }

    public var absentReason: AbsentReason? {
        if case .unavailable(let reason) = self { return reason }
        return nil
    }

    public var artifactId: String? {
        if case .retained(let artifactId, _) = self { return artifactId }
        return nil
    }

    public var sha256: String? {
        if case .retained(_, let sha256) = self { return sha256 }
        return nil
    }
}

public struct L2EvidenceExplanation: Equatable {
    public let reason: AbsentReason
    public let title: String
    public let detail: String
    /// Always false: none of these states permit reconstructing discarded pixels.
    public let impliesRecoverable: Bool

    public init(
        reason: AbsentReason,
        title: String,
        detail: String,
        impliesRecoverable: Bool = false
    ) {
        self.reason = reason
        self.title = title
        self.detail = detail
        self.impliesRecoverable = impliesRecoverable
    }
}

public enum L2EvidenceCopy {
    /// The four explicit unavailable states the ticket requires, plus a safe generic
    /// fallback for other schema absence reasons.
    public static func explanation(for reason: AbsentReason) -> L2EvidenceExplanation {
        switch reason {
        case .pruned:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Capture pruned",
                detail: "Minimal recording discarded transient frames after verification. "
                    + "The discarded pixels cannot be recovered, replayed, or reconstructed."
            )
        case .redactedByPolicy:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Redacted by policy",
                detail: "Sensitive content was removed before storage. The original pixels "
                    + "are not retained and cannot be recovered from this trace."
            )
        case .notExposed:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Not exposed",
                detail: "This backend or run never exposed the artifact, so there is nothing "
                    + "to show. Unavailable is not the same as empty or zero."
            )
        case .missingArtifact:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Artifact missing",
                detail: "The reference exists but its private blob is unavailable. It is not "
                    + "recoverable from this trace."
            )
        case .expired:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Artifact expired",
                detail: "Retention expired for this private artifact; no pixels remain to show."
            )
        case .unsupportedCapability:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Unsupported by this backend",
                detail: "The selected backend does not expose this evidence. Pip does not "
                    + "substitute another model's internals for it."
            )
        case .redactedByProvider:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Redacted by provider",
                detail: "The provider withheld this content. Neither raw text nor a summary "
                    + "is available."
            )
        case .notApplicable:
            return L2EvidenceExplanation(
                reason: reason,
                title: "Not applicable",
                detail: "This step never had this evidence category."
            )
        }
    }

    public static var requiredReasons: [AbsentReason] {
        [.pruned, .redactedByPolicy, .notExposed, .missingArtifact]
    }
}

// MARK: - Reasoning provenance

public struct L2ReasoningPresentation: Equatable {
    // Fully qualified: the L4 Reasoning Workbench declares its own UI-local
    // `ReasoningProvenance` in this same module, and L2 must stay on the frozen
    // Schema v1 wire enum (`native_thinking`, `prompted_cot`, ...).
    public let provenance: PipSchema.ReasoningProvenance
    public let flowType: String
    public let rawText: String?
    public let summaryText: String?
    public let editedText: String?
    public let thinkingTokenCount: Int?
    public let candidateCount: Int
    public let candidateScores: [String]
    public let notice: String?

    /// The provenance rules are applied here, once, so no view can leak a provider
    /// summary into the raw field.
    public init(
        provenance: PipSchema.ReasoningProvenance,
        flowType: String,
        rawText: String?,
        summaryText: String?,
        editedText: String?,
        thinkingTokenCount: Int? = nil,
        candidateCount: Int = 0,
        candidateScores: [String] = []
    ) {
        self.provenance = provenance
        self.flowType = flowType
        self.thinkingTokenCount = thinkingTokenCount
        self.candidateCount = candidateCount
        self.candidateScores = candidateScores
        switch provenance {
        case .nativeThinking, .promptedCot:
            self.rawText = rawText
            self.summaryText = nil
            self.editedText = editedText
            self.notice = rawText == nil
                ? "Reasoning text was not exposed for this step (absent_reason=not_exposed)."
                : nil
        case .humanEdited:
            self.rawText = rawText
            self.summaryText = nil
            self.editedText = editedText
            self.notice = editedText == nil
                ? "No human-edited text is attached to this trace."
                : "This trace contains a human edit; the edit is not asserted to reveal private reasoning."
        case .providerSummarized:
            // Never place a provider summary in the raw slot.
            self.rawText = nil
            self.summaryText = summaryText
            self.editedText = nil
            self.notice = summaryText == nil
                ? "The provider did not expose even a summary for this step."
                : "Provider summary only; raw reasoning is unavailable."
        case .redactedByProvider:
            self.rawText = nil
            self.summaryText = nil
            self.editedText = nil
            self.notice = "The provider redacted its reasoning. Raw text, summary and edited "
                + "text are all absent by contract."
        }
    }

    public var provenanceLabel: String {
        switch provenance {
        case .nativeThinking: return "Native thinking"
        case .promptedCot: return "Prompted rationale"
        case .humanEdited: return "Human edited"
        case .providerSummarized: return "Provider summary"
        case .redactedByProvider: return "Redacted by provider"
        }
    }

    /// What the card may show, already respecting provenance. `nil` means an explicit
    /// unavailable state is rendered instead.
    public var displayText: String? {
        rawText ?? summaryText ?? editedText
    }

    public static func from(_ trace: ReasoningTrace) -> L2ReasoningPresentation {
        L2ReasoningPresentation(
            provenance: trace.provenance,
            flowType: trace.flowType,
            rawText: trace.rawText.resolved,
            summaryText: trace.summaryText.resolved,
            editedText: trace.editedText.resolved,
            thinkingTokenCount: trace.thinkingTokenCount.resolved,
            candidateCount: trace.candidateScores.count,
            candidateScores: trace.candidateScores.map { candidate in
                if let score = candidate.score.resolved {
                    return "\(candidate.candidateId): \(String(format: "%.3f", score))"
                }
                return candidate.candidateId
            }
        )
    }
}

// MARK: - Prompt anchor

public struct L2PromptAnchor: Equatable {
    public let goalText: String
    public let constraints: [String]
    public let pinned: Bool
    public let trustLabel: TrustLabel
    public let verifiedLedger: [String]

    public init(
        goalText: String,
        constraints: [String],
        pinned: Bool = true,
        trustLabel: TrustLabel = .user,
        verifiedLedger: [String] = []
    ) {
        self.goalText = goalText
        self.constraints = constraints
        self.pinned = pinned
        self.trustLabel = trustLabel
        self.verifiedLedger = verifiedLedger
    }

    public static let empty = L2PromptAnchor(goalText: "", constraints: [])
}

// MARK: - Stage chips

public enum L2StageChip: String, Codable, CaseIterable, Identifiable {
    case perception
    case grounding
    case context
    case prompt
    case reasoning
    case sampling
    case memory
    case policy
    case verifier

    public var id: String { rawValue }

    public var label: String {
        rawValue.capitalized
    }

    /// Stage tuning opens the L3 container.
    public var targetDepth: PipDepth { .l3 }

    /// Catalog stage this chip tunes. Chips without a dedicated M1 stage map to
    /// the nearest stage that actually has controls.
    public var catalogStage: ConfigStage {
        switch self {
        case .perception, .grounding: return .perception
        case .context, .prompt, .reasoning, .sampling: return .reasoning
        case .memory, .policy, .verifier: return .execution
        }
    }
}

// MARK: - Coordinate readout

public struct L2CoordinateReadout: Equatable {
    public let imagePoint: Point?
    public let desktopPoint: Point?
    public let displayId: String?
    public let backingScale: Double?
    public let summary: String

    public init(
        imagePoint: Point?,
        desktopPoint: Point?,
        displayId: String?,
        backingScale: Double?,
        summary: String
    ) {
        self.imagePoint = imagePoint
        self.desktopPoint = desktopPoint
        self.displayId = displayId
        self.backingScale = backingScale
        self.summary = summary
    }

    public static func make(
        target: ProposalTarget?,
        transform: CoordinateTransform?,
        backingScale: Double? = nil
    ) -> L2CoordinateReadout {
        guard let coordinates = target?.coordinates else {
            return L2CoordinateReadout(
                imagePoint: nil,
                desktopPoint: nil,
                displayId: nil,
                backingScale: backingScale,
                summary: "No coordinate target was recorded for this step."
            )
        }
        let imagePoint: Point? = coordinates.space == .imagePixels
            ? coordinates.point
            : nil
        let desktopPoint: Point?
        if coordinates.space == .desktopPoints {
            desktopPoint = coordinates.point
        } else if let transform {
            desktopPoint = transform.imageToDesktop(coordinates.point)
        } else {
            desktopPoint = nil
        }
        var parts: [String] = []
        parts.append("display \(coordinates.displayId)")
        if let imagePoint {
            parts.append(String(format: "image (%.1f, %.1f)", imagePoint.x, imagePoint.y))
        }
        if let desktopPoint {
            parts.append(String(format: "desktop (%.1f, %.1f)", desktopPoint.x, desktopPoint.y))
        } else {
            parts.append("desktop transform unavailable")
        }
        if let backingScale {
            parts.append(String(format: "backing %.2fx", backingScale))
        }
        return L2CoordinateReadout(
            imagePoint: imagePoint,
            desktopPoint: desktopPoint,
            displayId: coordinates.displayId,
            backingScale: backingScale,
            summary: parts.joined(separator: " · ")
        )
    }
}

// MARK: - Step presentation

public struct L2StepPresentation: Identifiable, Equatable {
    public let stepId: String
    public let index: Int
    public let state: String
    public let actionSummary: String
    public let expectedChange: String?
    public let verdict: OutcomeVerdict?
    public let elapsedMS: Int?
    public let generation: Int
    public let before: L2EvidenceState
    public let after: L2EvidenceState
    public let target: ProposalTarget?
    public let coordinateTransform: CoordinateTransform?
    public let backingScale: Double?
    public let promptAnchor: L2PromptAnchor
    public let reasoning: L2ReasoningPresentation?
    public let proposal: Proposal?
    public let outcome: Outcome?
    public let unavailableNote: String?

    public var id: String { stepId }

    public init(
        stepId: String,
        index: Int,
        state: String = "unknown",
        actionSummary: String,
        expectedChange: String? = nil,
        verdict: OutcomeVerdict? = nil,
        elapsedMS: Int? = nil,
        generation: Int = 0,
        before: L2EvidenceState = .unavailable(.notApplicable),
        after: L2EvidenceState = .unavailable(.notApplicable),
        target: ProposalTarget? = nil,
        coordinateTransform: CoordinateTransform? = nil,
        backingScale: Double? = nil,
        promptAnchor: L2PromptAnchor = .empty,
        reasoning: L2ReasoningPresentation? = nil,
        proposal: Proposal? = nil,
        outcome: Outcome? = nil,
        unavailableNote: String? = nil
    ) {
        self.stepId = stepId
        self.index = index
        self.state = state
        self.actionSummary = actionSummary
        self.expectedChange = expectedChange
        self.verdict = verdict
        self.elapsedMS = elapsedMS
        self.generation = generation
        self.before = before
        self.after = after
        self.target = target
        self.coordinateTransform = coordinateTransform
        self.backingScale = backingScale
        self.promptAnchor = promptAnchor
        self.reasoning = reasoning
        self.proposal = proposal
        self.outcome = outcome
        self.unavailableNote = unavailableNote
    }

    public var coordinateReadout: L2CoordinateReadout {
        L2CoordinateReadout.make(
            target: target,
            transform: coordinateTransform,
            backingScale: backingScale
        )
    }

    /// Explicit unavailable explanations for both captures. Empty when both are
    /// retained.
    public var evidenceExplanations: [L2EvidenceExplanation] {
        var explanations: [L2EvidenceExplanation] = []
        if let reason = before.absentReason {
            explanations.append(L2EvidenceCopy.explanation(for: reason))
        }
        if let reason = after.absentReason {
            explanations.append(L2EvidenceCopy.explanation(for: reason))
        }
        return explanations
    }
}

// MARK: - Deep actions

public enum L2DeepAction: String, Codable, CaseIterable {
    case forkFromStep = "fork_from_step"
    case predictOnly = "predict_only"

    public var label: String {
        switch self {
        case .forkFromStep: return "Fork from Step"
        case .predictOnly: return "Predict Only"
        }
    }
}

public struct L2ActionAvailability: Equatable {
    public let action: L2DeepAction
    public let enabled: Bool
    public let reason: String?
    public let warning: String?

    public init(action: L2DeepAction, enabled: Bool, reason: String? = nil, warning: String? = nil) {
        self.action = action
        self.enabled = enabled
        self.reason = reason
        self.warning = warning
    }
}

public enum L2DeepActionPolicy {
    /// Fork and predict-only both need frozen inputs. When the model input was
    /// pruned or redacted the control is disabled with the exact reason; it never
    /// suggests that discarded pixels can be reconstructed.
    public static func availability(
        for action: L2DeepAction,
        step: L2StepPresentation
    ) -> L2ActionAvailability {
        let hasFrozenInput = step.before.isRetained
        switch action {
        case .forkFromStep:
            guard hasFrozenInput else {
                return L2ActionAvailability(
                    action: action,
                    enabled: false,
                    reason: "Fork needs a retained capture for \(step.stepId); this step has none."
                )
            }
            return L2ActionAvailability(
                action: action,
                enabled: true,
                warning: "Fork branches from frozen inputs with an explicit diff. It does not "
                    + "touch the live desktop."
            )
        case .predictOnly:
            guard hasFrozenInput else {
                return L2ActionAvailability(
                    action: action,
                    enabled: false,
                    reason: "Predict-only needs the exact model input, which was not retained."
                )
            }
            return L2ActionAvailability(
                action: action,
                enabled: true,
                warning: "Predict-only reruns inference on frozen inputs with zero desktop side effects."
            )
        }
    }
}

// MARK: - Drawer model

public struct L2DrawerModel: Equatable {
    public let runId: String?
    public private(set) var steps: [L2StepPresentation]
    public private(set) var selectedStepId: String?
    public private(set) var imageLayer: L2ImageLayer
    public private(set) var recordingDepth: PipRecordingDepth
    public private(set) var isOpen: Bool

    public init(
        runId: String? = nil,
        steps: [L2StepPresentation] = [],
        selectedStepId: String? = nil,
        imageLayer: L2ImageLayer = .raw,
        recordingDepth: PipRecordingDepth = .minimal,
        isOpen: Bool = false
    ) {
        self.runId = runId
        self.steps = steps
        self.selectedStepId = selectedStepId ?? steps.first?.stepId
        self.imageLayer = imageLayer
        self.recordingDepth = recordingDepth
        self.isOpen = isOpen
    }

    public var selectedStep: L2StepPresentation? {
        guard let selectedStepId else { return nil }
        return steps.first { $0.stepId == selectedStepId }
    }

    public mutating func select(stepId: String) {
        guard steps.contains(where: { $0.stepId == stepId }) else { return }
        selectedStepId = stepId
    }

    public mutating func setImageLayer(_ layer: L2ImageLayer) {
        imageLayer = layer
    }

    public mutating func setRecordingDepth(_ depth: PipRecordingDepth) {
        recordingDepth = depth
    }

    /// Closing never clears selection, image layer, depth or pause state.
    public mutating func close() {
        isOpen = false
    }

    public mutating func reopen() {
        isOpen = true
    }

    public var recordingDepthNote: String {
        PipRecordingDepth.futureOnlyNote
    }
}

// MARK: - Views

public struct L2StepDrawer: View {
    @ObservedObject private var store: PipShellStore
    @Environment(\.pipTheme) private var theme

    public init(store: PipShellStore) {
        self.store = store
    }

    public var body: some View {
        VStack(spacing: 0) {
            statusBar
            Divider()
                .overlay(theme.palette.hairline.swiftUIColor)
            if store.state.steps.isEmpty {
                emptyState
            } else {
                ViewThatFits(in: .horizontal) {
                    HSplitView {
                        timeline
                            .frame(minWidth: 200, idealWidth: 224, maxWidth: 280)
                        detail
                            .frame(minWidth: 360, maxWidth: .infinity)
                    }
                    VStack(spacing: 0) {
                        timeline
                            .frame(height: 168)
                        Divider()
                            .overlay(theme.palette.hairline.swiftUIColor)
                        detail
                    }
                }
            }
        }
        .frame(minWidth: 480, minHeight: 360)
        .background(PipSurfaceBackground(cornerRadius: PipRadius.large))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.large, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Step and run drawer"))
    }

    private var statusBar: some View {
        HStack(spacing: PipSpacing.betweenControls) {
            Button {
                store.send(.escape)
            } label: {
                Label("Back", systemImage: "chevron.left")
                    .labelStyle(.iconOnly)
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(Text("Back one level"))
            Text("Step & Run")
                .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            if let runId = store.state.replayRunId {
                PipMonoReadout("run \(runId)", accessibleLabel: "Run \(runId)")
            }
            Spacer()
            recordingDepthControl
        }
        .padding(.horizontal, PipSpacing.drawerHorizontal)
        .padding(.vertical, PipSpacing.withinGroup)
        .accessibilityElement(children: .contain)
    }

    private var recordingDepthControl: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Text("Recording")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Picker(
                "Recording depth",
                selection: Binding(
                    get: { store.state.recordingDepth },
                    set: { store.send(.setRecordingDepth($0)) }
                )
            ) {
                ForEach(PipRecordingDepth.allCases) { depth in
                    Text(depth.displayName).tag(depth)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .frame(width: 190)
            .accessibilityLabel(Text("Recording depth"))
            .accessibilityHint(Text(PipRecordingDepth.futureOnlyNote))
        }
    }

    private var emptyState: some View {
        VStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: "list.bullet.rectangle")
                .font(.system(size: 22))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("No steps retained yet")
                .font(PipTypeRole.body.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text("Start a goal, or load the M0·3 replay fixture for the permission-free practice path.")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 360)
        }
        .padding(PipSpacing.betweenSections)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("No steps retained. Start a goal or load a replay fixture."))
    }

    private var timeline: some View {
        VStack(alignment: .leading, spacing: 0) {
            Text("Steps")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .padding(.horizontal, PipSpacing.withinGroup)
                .padding(.vertical, PipSpacing.withinGroup)
            ScrollView {
                LazyVStack(spacing: 2) {
                    ForEach(store.state.steps) { step in
                        timelineRow(step)
                    }
                }
                .padding(.horizontal, 6)
                .padding(.bottom, PipSpacing.withinGroup)
            }
        }
        .background(theme.palette.canvas.swiftUIColor.opacity(0.35))
    }

    private func timelineRow(_ step: L2StepPresentation) -> some View {
        let isSelected = store.state.selectedStepId == step.stepId
        return Button {
            store.send(.selectStep(step.stepId))
        } label: {
            HStack(spacing: PipSpacing.withinGroup) {
                Text("\(step.index + 1)")
                    .font(PipTypeRole.monospaced.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .frame(width: 18, alignment: .trailing)
                VStack(alignment: .leading, spacing: 1) {
                    Text(step.actionSummary)
                        .font(PipTypeRole.metadata.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .lineLimit(1)
                    HStack(spacing: 4) {
                        verdictGlyph(step.verdict)
                        Text(step.elapsedMS.map { "\($0) ms" } ?? step.state)
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                            .lineLimit(1)
                    }
                }
                Spacer(minLength: 0)
            }
            .padding(.horizontal, PipSpacing.withinGroup)
            .padding(.vertical, 6)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .fill(isSelected ? theme.palette.accent.swiftUIColor.opacity(0.12) : .clear)
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text("Step \(step.index + 1), \(step.actionSummary)"))
        .accessibilityValue(Text(step.verdict?.rawValue ?? "verdict unavailable"))
        .accessibilityAddTraits(isSelected ? [.isSelected] : [])
    }

    @ViewBuilder
    private func verdictGlyph(_ verdict: OutcomeVerdict?) -> some View {
        switch verdict {
        case .confirmed:
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(theme.palette.success.swiftUIColor)
                .accessibilityLabel(Text("Confirmed"))
        case .contradicted:
            Image(systemName: "xmark.octagon.fill")
                .foregroundStyle(theme.palette.danger.swiftUIColor)
                .accessibilityLabel(Text("Contradicted"))
        case .unknown, .none:
            Image(systemName: "questionmark.circle")
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel(Text("Unknown verdict"))
        }
    }

    @ViewBuilder
    private var detail: some View {
        if let step = store.state.selectedStepPresentation {
            ScrollView {
                VStack(alignment: .leading, spacing: PipSpacing.betweenSections) {
                    stepHeader(step)
                    evidenceSection(step)
                    decisionCard(step)
                    stageChips
                    deepActions(step)
                }
                .padding(PipSpacing.drawerHorizontal)
            }
        } else {
            Text("Select a step to inspect it.")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private func stepHeader(_ step: L2StepPresentation) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
                Text("Step \(step.index + 1)")
                    .font(PipTypeRole.title.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(step.actionSummary)
                    .font(PipTypeRole.body.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer()
                if let verdict = step.verdict {
                    Text(verdict.rawValue.capitalized)
                        .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 2)
                        .background(
                            Capsule().fill(theme.palette.muted.swiftUIColor.opacity(0.16))
                        )
                }
            }
            HStack(spacing: PipSpacing.betweenControls) {
                PipMonoReadout("step \(step.stepId)")
                PipMonoReadout("generation \(step.generation)")
                if let elapsed = step.elapsedMS {
                    PipMonoReadout("\(elapsed) ms", accessibleLabel: "\(elapsed) milliseconds")
                }
            }
            if let expected = step.expectedChange {
                Text("Expected: \(expected)")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            if let note = step.unavailableNote {
                Text(note)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
            }
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Step \(step.index + 1) details"))
    }

    private func evidenceSection(_ step: L2StepPresentation) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            HStack {
                Text("Target proof")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                layerSwitcher
            }
            HStack(alignment: .top, spacing: PipSpacing.betweenControls) {
                evidencePane(title: "Before", evidence: step.before, layer: store.state.imageLayer)
                evidencePane(title: "After", evidence: step.after, layer: store.state.imageLayer)
            }
            HStack(spacing: PipSpacing.withinGroup) {
                Image(systemName: "scope")
                    .font(.system(size: 12))
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .accessibilityHidden(true)
                PipMonoReadout(step.coordinateReadout.summary, accessibleLabel: "Target coordinates")
            }
            ForEach(
                Array(step.evidenceExplanations.enumerated()),
                id: \.offset
            ) { entry in
                evidenceUnavailableNote(entry.element)
            }
        }
    }

    private var layerSwitcher: some View {
        Picker(
            "Image layer",
            selection: Binding(
                get: { store.state.imageLayer },
                set: { store.send(.setImageLayer($0)) }
            )
        ) {
            ForEach(L2ImageLayer.allCases) { layer in
                Text(layer.displayName).tag(layer)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .frame(width: 300)
        .accessibilityLabel(Text("Image layer"))
    }

    private func evidencePane(
        title: String,
        evidence: L2EvidenceState,
        layer: L2ImageLayer
    ) -> some View {
        let explanation = evidence.absentReason.map { L2EvidenceCopy.explanation(for: $0) }
        return VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack {
                Text(title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Text(layer.displayName)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            if let artifactId = evidence.artifactId {
                retainedEvidencePane(
                    title: title,
                    artifactId: artifactId,
                    sha256: evidence.sha256
                )
            } else if let explanation {
                unavailableEvidencePane(title: title, explanation: explanation)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func retainedEvidencePane(
        title: String,
        artifactId: String,
        sha256: String?
    ) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: 6) {
                Image(systemName: "photo")
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Retained artifact")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            PipMonoReadout(artifactId, accessibleLabel: "\(title) artifact \(artifactId)")
            if let sha256 {
                PipMonoReadout(
                    String(sha256.prefix(16)) + "…",
                    accessibleLabel: "Artifact hash prefix"
                )
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.canvas.swiftUIColor.opacity(0.4))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }

    private func unavailableEvidencePane(
        title: String,
        explanation: L2EvidenceExplanation
    ) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: 6) {
                Image(systemName: "eye.slash")
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
                    .accessibilityHidden(true)
                Text(explanation.title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            Text(explanation.detail)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(PipSpacing.withinGroup)
        .background(theme.palette.warning.swiftUIColor.opacity(0.08))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text(
            "\(title) evidence unavailable: \(explanation.title). \(explanation.detail)"
        ))
    }

    private func evidenceUnavailableNote(_ explanation: L2EvidenceExplanation) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Image(systemName: "info.circle")
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text("\(explanation.title): \(explanation.detail)")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
        .accessibilityElement(children: .combine)
    }

    private func decisionCard(_ step: L2StepPresentation) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Prompt Anchor → Reasoning → Decided Output")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)

            promptAnchor(step.promptAnchor)
            reasoningSection(step.reasoning)
            decidedOutput(step)
            outcomeSection(step.outcome, fallback: step.verdict)
        }
        .padding(PipSpacing.betweenControls)
        .background(theme.palette.canvas.swiftUIColor.opacity(0.32))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
    }

    private func promptAnchor(_ anchor: L2PromptAnchor) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: 6) {
                Image(systemName: anchor.pinned ? "pin.fill" : "pin.slash")
                    .font(.system(size: 10))
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                    .accessibilityHidden(true)
                Text("Prompt anchor")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(anchor.trustLabel.rawValue)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Spacer()
                Text(anchor.pinned ? "Pinned" : "Not pinned")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            Text(anchor.goalText.isEmpty ? "Goal text unavailable for this practice step." : anchor.goalText)
                .font(PipTypeRole.body.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .fixedSize(horizontal: false, vertical: true)
            if !anchor.constraints.isEmpty {
                ForEach(anchor.constraints, id: \.self) { constraint in
                    Text("• \(constraint)")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            }
            if !anchor.verifiedLedger.isEmpty {
                Text("Verified: \(anchor.verifiedLedger.joined(separator: " · "))")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Prompt anchor, goal and constraints"))
    }

    private func reasoningSection(_ reasoning: L2ReasoningPresentation?) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: 6) {
                Text("Reasoning")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if let reasoning {
                    Text(reasoning.provenanceLabel)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Text(reasoning.flowType)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                Spacer()
            }
            if let reasoning {
                if let text = reasoning.displayText {
                    Text(text)
                        .font(PipTypeRole.body.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if let notice = reasoning.notice {
                    Text(notice)
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
                if reasoning.candidateCount > 0 {
                    Text("Candidates: \(reasoning.candidateScores.joined(separator: ", "))")
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
            } else {
                Text("Reasoning was not retained for this step.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Reasoning trace"))
    }

    private func decidedOutput(_ step: L2StepPresentation) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Decided output")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            if let proposal = step.proposal {
                HStack(spacing: PipSpacing.withinGroup) {
                    Text(proposal.actionType.rawValue)
                        .font(PipTypeRole.monospaced.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    if let text = proposal.payload?.text.resolved {
                        Text(text)
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                            .lineLimit(3)
                            .textSelection(.enabled)
                    }
                }
                Text(proposal.expectedVisibleChange)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else if step.verdict != nil {
                Text("Typed proposal was not retained at this recording depth.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                Text("No typed action was recorded for this step.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Decided output"))
    }

    private func outcomeSection(_ outcome: Outcome?, fallback: OutcomeVerdict?) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.base) {
            HStack(spacing: 6) {
                Text("Outcome")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if let verdict = outcome?.verdict ?? fallback {
                    Text(verdict.rawValue)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                } else {
                    Text("unknown")
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }
                Spacer()
            }
            if let outcome {
                ForEach(outcome.verifierEvidence, id: \.signalId) { signal in
                    HStack(spacing: 6) {
                        Text(signal.signalType.rawValue)
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        Text(signal.verdict.rawValue)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        if let detail = signal.detail.resolved {
                            Text(detail)
                                .font(PipTypeRole.caption.font(in: theme))
                                .foregroundStyle(theme.palette.muted.swiftUIColor)
                                .lineLimit(1)
                        }
                    }
                }
                if outcome.unresolved {
                    Text("Dispatch unresolved: a missing acknowledgement is never replayed automatically.")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                }
            } else {
                Text("No verified outcome is attached to this step.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text("Verification outcome"))
    }

    private var stageChips: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Jump to stage")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            FlowLayout(spacing: 6) {
                ForEach(L2StageChip.allCases) { chip in
                    Button(chip.label) {
                        store.send(.stageJump(chip))
                    }
                    .buttonStyle(.plain)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                    .padding(.horizontal, 8)
                    .padding(.vertical, 3)
                    .background(
                        Capsule().fill(theme.palette.muted.swiftUIColor.opacity(0.12))
                    )
                    .accessibilityLabel(Text("Open \(chip.label) stage tuning at L3"))
                }
            }
        }
    }

    private func deepActions(_ step: L2StepPresentation) -> some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Fork / Predict Only")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            HStack(spacing: PipSpacing.betweenControls) {
                ForEach(L2DeepAction.allCases, id: \.rawValue) { action in
                    let availability = L2DeepActionPolicy.availability(for: action, step: step)
                    Button(action.label) {
                        if availability.enabled {
                            store.send(.deepAction(action, stepId: step.stepId))
                        } else {
                            store.send(.notice(availability.reason ?? "Unavailable for this step."))
                        }
                    }
                    .disabled(!availability.enabled)
                    .help(availability.reason ?? availability.warning ?? "")
                    .accessibilityLabel(Text(action.label))
                    .accessibilityHint(Text(availability.reason ?? availability.warning ?? ""))
                }
                Spacer()
                Text(PipRecordingDepth.futureOnlyNote)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .lineLimit(2)
                    .frame(maxWidth: 260, alignment: .trailing)
            }
        }
    }
}

/// Minimal wrapping layout for stage chips (macOS 13+ `Layout`).
struct FlowLayout: Layout {
    var spacing: CGFloat = 6

    func sizeThatFits(
        proposal: ProposedViewSize,
        subviews: Subviews,
        cache: inout ()
    ) -> CGSize {
        let maxWidth = proposal.width ?? 480
        var rowWidth: CGFloat = 0
        var rowHeight: CGFloat = 0
        var totalHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if rowWidth + size.width > maxWidth && rowWidth > 0 {
                totalHeight += rowHeight + spacing
                rowWidth = 0
                rowHeight = 0
            }
            rowWidth += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        return CGSize(width: maxWidth, height: totalHeight + rowHeight)
    }

    func placeSubviews(
        in bounds: CGRect,
        proposal: ProposedViewSize,
        subviews: Subviews,
        cache: inout ()
    ) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x + size.width > bounds.maxX && x > bounds.minX {
                x = bounds.minX
                y += rowHeight + spacing
                rowHeight = 0
            }
            subview.place(
                at: CGPoint(x: x, y: y),
                anchor: .topLeading,
                proposal: ProposedViewSize(width: size.width, height: size.height)
            )
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}
