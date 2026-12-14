// Step-graph and hook lab view (M5·1).
//
// Mirrors the eight hookable stages in `pip_workbenches.agent.hooks_lab` and the
// M0·3 registration/mode vocabulary. Attaching a tap or mutating middleware here
// only ever runs on an isolated fork; Review/Verify mutations are rechecked
// against the immutable policy gate and independent evaluator, and the recorded
// before/after hashes plus JSON diff paths are shown verbatim.

import SwiftUI

public enum L4HookStage: String, CaseIterable, Identifiable, Codable {
    case onObserve = "on_observe"
    case onContext = "on_context"
    case onPrompt = "on_prompt"
    case onReason = "on_reason"
    case onPropose = "on_propose"
    case onReview = "on_review"
    case onVerify = "on_verify"
    case onMemory = "on_memory"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .onObserve: return "Observe"
        case .onContext: return "Context"
        case .onPrompt: return "Prompt"
        case .onReason: return "Reason"
        case .onPropose: return "Propose"
        case .onReview: return "Review"
        case .onVerify: return "Verify"
        case .onMemory: return "Memory"
        }
    }

    /// Review and Verify are the guarded stages: a mutating hook here can never
    /// relax the immutable policy gate or replace the independent evaluator.
    public var isGuarded: Bool {
        self == .onReview || self == .onVerify
    }

    public var guardNote: String? {
        switch self {
        case .onReview:
            return "Rechecked against the immutable M2·1 policy gate; the verdict cannot be relaxed."
        case .onVerify:
            return "Rechecked against the independent evaluator; a user-edited verifier never decides ground truth."
        default:
            return nil
        }
    }
}

public enum L4HookMode: String, CaseIterable, Identifiable, Codable {
    case readOnlyTap = "read_only_tap"
    case mutatingMiddleware = "mutating_middleware"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .readOnlyTap: return "Tap"
        case .mutatingMiddleware: return "Mutate"
        }
    }

    public var detail: String {
        switch self {
        case .readOnlyTap: return "Inspect only; cannot change the fork payload."
        case .mutatingMiddleware: return "Bounded mutation on the isolated fork only."
        }
    }
}

public enum L4HookOutcome: String, CaseIterable, Codable, Equatable {
    case applied
    case skipped
    case timeout
    case error
    case rejected
}

public struct L4HookAttachment: Identifiable, Equatable {
    public let id: String
    public let stage: L4HookStage
    public let mode: L4HookMode
    public var label: String

    public init(id: String, stage: L4HookStage, mode: L4HookMode, label: String) {
        self.id = id
        self.stage = stage
        self.mode = mode
        self.label = label
    }
}

/// One recorded hook invocation, including the exact hashes and diff paths the
/// Python lab wrote to `EvidenceStore`.
public struct L4HookDiffRecord: Identifiable, Equatable {
    public let id: String
    public let stage: L4HookStage
    public let hookId: String
    public let mode: L4HookMode
    public let outcome: L4HookOutcome
    public let beforeHash: String
    public let afterHash: String?
    public let mutated: Bool
    public let mutationBytes: Int
    public let diffPaths: [String]
    public let changeCount: Int
    public let authorityNote: String?

    public init(
        id: String,
        stage: L4HookStage,
        hookId: String,
        mode: L4HookMode,
        outcome: L4HookOutcome,
        beforeHash: String,
        afterHash: String?,
        mutated: Bool,
        mutationBytes: Int,
        diffPaths: [String],
        changeCount: Int,
        authorityNote: String? = nil
    ) {
        self.id = id
        self.stage = stage
        self.hookId = hookId
        self.mode = mode
        self.outcome = outcome
        self.beforeHash = beforeHash
        self.afterHash = afterHash
        self.mutated = mutated
        self.mutationBytes = mutationBytes
        self.diffPaths = diffPaths
        self.changeCount = changeCount
        self.authorityNote = authorityNote
    }

    public var beforeHashPrefix: String { String(beforeHash.prefix(12)) + "…" }
    public var afterHashPrefix: String {
        guard let afterHash else { return "no mutation" }
        return String(afterHash.prefix(12)) + "…"
    }
}

/// Pure view model for the step graph. No desktop input, no model call.
public struct L4StepGraphModel: Equatable {
    public static let stageOrder: [L4HookStage] = L4HookStage.allCases
    public static let isolatedForkNote =
        "Every hook runs on an isolated predict-only fork. The frozen baseline is re-hashed after each run."
    public static let mutationAuthorityNote =
        "Mutating hooks at Review and Verify are rechecked against the immutable policy gate and independent evaluator."

    public private(set) var attachments: [L4HookAttachment]
    public private(set) var records: [L4HookDiffRecord]
    public private(set) var selectedStage: L4HookStage

    public init(
        attachments: [L4HookAttachment] = [],
        records: [L4HookDiffRecord] = [],
        selectedStage: L4HookStage = .onContext
    ) {
        self.attachments = attachments
        self.records = records
        self.selectedStage = selectedStage
    }

    public mutating func select(_ stage: L4HookStage) {
        selectedStage = stage
    }

    @discardableResult
    public mutating func attach(stage: L4HookStage, mode: L4HookMode) -> L4HookAttachment {
        let attachment = L4HookAttachment(
            id: "hook-\(attachments.count + 1)-\(stage.rawValue)",
            stage: stage,
            mode: mode,
            label: "\(stage.title) · \(mode.title)"
        )
        attachments.append(attachment)
        return attachment
    }

    public mutating func detach(id: String) {
        attachments.removeAll { $0.id == id }
    }

    public func attachments(for stage: L4HookStage) -> [L4HookAttachment] {
        attachments.filter { $0.stage == stage }
    }

    public mutating func record(_ record: L4HookDiffRecord) {
        records.append(record)
    }

    public func records(for stage: L4HookStage) -> [L4HookDiffRecord] {
        records.filter { $0.stage == stage }
    }

    public var hasGuardedMutation: Bool {
        attachments.contains { $0.stage.isGuarded && $0.mode == .mutatingMiddleware }
    }
}

public struct L4StepGraphHookView: View {
    @Environment(\.pipTheme) private var theme
    @State private var model: L4StepGraphModel

    public init(model: L4StepGraphModel = L4StepGraphModel()) {
        _model = State(initialValue: model)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            header
            HStack(alignment: .top, spacing: PipSpacing.betweenSections) {
                stageList
                    .frame(minWidth: 260, maxWidth: 320, alignment: .topLeading)
                Divider().overlay(theme.palette.hairline.swiftUIColor)
                detail
                    .frame(maxWidth: .infinity, alignment: .topLeading)
            }
        }
        .accessibilityElement(children: .contain)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Step graph · eight hookable stages")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text(L4StepGraphModel.isolatedForkNote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            Text(L4StepGraphModel.mutationAuthorityNote)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private var stageList: some View {
        VStack(spacing: 2) {
            ForEach(L4StepGraphModel.stageOrder) { stage in
                stageRow(stage)
            }
        }
    }

    private func stageRow(_ stage: L4HookStage) -> some View {
        let selected = model.selectedStage == stage
        let attachmentCount = model.attachments(for: stage).count
        return Button {
            model.select(stage)
        } label: {
            HStack(spacing: PipSpacing.withinGroup) {
                Text(stage.title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: selected ? .semibold : .regular))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if stage.isGuarded {
                    Image(systemName: "lock.shield")
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                        .accessibilityHidden(true)
                }
                Spacer(minLength: 0)
                if attachmentCount > 0 {
                    Text("\(attachmentCount)")
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.accent.swiftUIColor)
                }
            }
            .padding(.horizontal, PipSpacing.withinGroup)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .fill(
                        selected
                            ? theme.palette.accent.swiftUIColor.opacity(0.12)
                            : theme.palette.panel.swiftUIColor
                    )
            )
            .overlay(
                RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                    .stroke(
                        selected
                            ? theme.palette.accent.swiftUIColor
                            : theme.palette.hairline.swiftUIColor,
                        lineWidth: 1
                    )
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text("Stage \(stage.title), \(attachmentCount) hooks attached"))
    }

    private var detail: some View {
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            HStack(alignment: .firstTextBaseline) {
                Text(model.selectedStage.title)
                    .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                if model.selectedStage.isGuarded {
                    Text("Guarded")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                }
                Spacer(minLength: 0)
            }
            if let note = model.selectedStage.guardNote {
                Text(note)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: PipSpacing.withinGroup) {
                Button("Attach read-only tap") {
                    _ = model.attach(stage: model.selectedStage, mode: .readOnlyTap)
                }
                .accessibilityLabel(Text("Attach read-only tap at \(model.selectedStage.title)"))
                Button("Attach isolated middleware") {
                    _ = model.attach(stage: model.selectedStage, mode: .mutatingMiddleware)
                }
                .accessibilityLabel(
                    Text("Attach isolated mutating middleware at \(model.selectedStage.title)")
                )
                Spacer(minLength: 0)
            }
            attachmentList
            diffInspector
        }
    }

    private var attachmentList: some View {
        let attachments = model.attachments(for: model.selectedStage)
        return VStack(alignment: .leading, spacing: PipSpacing.base) {
            Text("Attached hooks")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if attachments.isEmpty {
                Text("No hook attached at this stage.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(attachments) { attachment in
                    HStack(spacing: PipSpacing.withinGroup) {
                        Text(attachment.label)
                            .font(PipTypeRole.metadata.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                        Text(attachment.mode.detail)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        Spacer(minLength: 0)
                        Button("Detach") { model.detach(id: attachment.id) }
                            .accessibilityLabel(Text("Detach \(attachment.label)"))
                    }
                }
            }
            if model.hasGuardedMutation {
                Text(
                    "A guarded mutation is attached. Its rechecked authority is shown "
                        + "with every recorded invocation."
                )
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.warning.swiftUIColor)
            }
        }
    }

    private var diffInspector: some View {
        let records = model.records(for: model.selectedStage)
        return VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Text("Recorded diff inspector")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
            if records.isEmpty {
                Text("No invocation recorded at this stage yet.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                ForEach(records) { record in
                    diffRow(record)
                }
            }
        }
        .padding(PipSpacing.withinGroup)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(theme.palette.panel.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous))
    }

    private func diffRow(_ record: L4HookDiffRecord) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 6) {
                Text(record.hookId)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(record.mode.title)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Text(record.outcome.rawValue)
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(
                        record.outcome == .applied
                            ? theme.palette.success.swiftUIColor
                            : theme.palette.warning.swiftUIColor
                    )
                Spacer(minLength: 0)
                Text(record.mutated ? "mutated" : "unchanged")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            PipMonoReadout(
                "before \(record.beforeHashPrefix) · after \(record.afterHashPrefix)",
                accessibleLabel: "Hook before and after hashes"
            )
            if record.changeCount > 0 {
                Text(
                    "\(record.changeCount) changes · \(record.mutationBytes) bytes · "
                        + record.diffPaths.joined(separator: ", ")
                )
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .textSelection(.enabled)
            }
            if let authorityNote = record.authorityNote {
                Text(authorityNote)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.warning.swiftUIColor)
            }
        }
        .accessibilityElement(children: .combine)
    }
}
