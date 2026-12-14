// The L0 Minimal Operator Bar and the L0→L2 composition (M1·1).
//
// Rendering follows `L0ElementAudit.visibleElements(for:)` exactly:
// Idle = goal field, profile pill, Start (3). Running = status/step chip, Pause,
// Stop, Take Over (4). Approval Required = Allow Once, Deny, expand explanation (3).
// Paused = Step, Resume, Take Over, Inspect (4). Completed/Stopped = Inspect, New Goal
// (2). Recording depth is not here; it is the L2 status control.
//
// The bar never shows a graph, raw prompt, token counter, layer slider or advanced
// knob. Approval shows the exact destination and payload plus bound hashes, schema
// version and rule summary, and the only positive answer is an M0·1 ApprovalGrant.

import Foundation
import SwiftUI

// MARK: - Root composition

public struct PipShellRootView: View {
    @ObservedObject private var store: PipShellStore
    @Environment(\.pipTheme) private var theme

    public init(store: PipShellStore) {
        self.store = store
    }

    public var body: some View {
        VStack(spacing: 0) {
            L0MinimalBarView(store: store)
            if store.state.depth >= .l1 {
                depthSurface
                    .padding(.top, PipSpacing.withinGroup)
                    .transition(.opacity)
            }
            if let notice = store.state.notice {
                noticeView(notice)
                    .padding(.top, PipSpacing.base)
            }
        }
        .padding(6)
        .frame(minWidth: 300, idealWidth: 432, maxWidth: .infinity)
        .background(Color.clear)
        .onExitCommand {
            store.send(.escape)
        }
        .animation(theme.animation(.depth), value: store.state.depth)
    }

    @ViewBuilder
    private var depthSurface: some View {
        switch store.state.depth {
        case .l0:
            EmptyView()
        case .l1:
            L1QuickControlsView(store: store)
        case .l2:
            L2StepDrawer(store: store)
        case .l3:
            VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                Text("Stage Tuning · L3")
                    .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(PipKeyboardLadder.stageTuningNotice)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(PipSpacing.betweenControls)
            .frame(width: 420, alignment: .leading)
            .background(PipSurfaceBackground(cornerRadius: PipRadius.medium))
            .accessibilityElement(children: .combine)
            .accessibilityLabel(Text("Stage tuning at L3. Controls arrive in M1.3."))
        }
    }

    private func noticeView(_ notice: PipShellNotice) -> some View {
        HStack(alignment: .top, spacing: 6) {
            Image(systemName: notice.isUnavailable ? "exclamationmark.circle" : "info.circle")
                .font(.system(size: 11))
                .foregroundStyle(notice.isUnavailable
                    ? theme.palette.warning.swiftUIColor
                    : theme.palette.muted.swiftUIColor)
                .accessibilityHidden(true)
            Text(notice.message)
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .lineLimit(3)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .padding(.horizontal, PipSpacing.withinGroup)
        .accessibilityElement(children: .combine)
        .accessibilityLabel(Text(notice.message))
    }
}

// MARK: - L0 bar

public struct L0MinimalBarView: View {
    @ObservedObject private var store: PipShellStore
    @FocusState private var goalFocused: Bool
    @Environment(\.pipTheme) private var theme

    public init(store: PipShellStore) {
        self.store = store
    }

    public var body: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            switch store.state.phase {
            case .idle:
                idleContent
            case .running:
                runningContent
            case .approvalRequired:
                approvalContent
            case .paused:
                pausedContent
            case .completed, .stopped:
                terminalContent
            }
        }
        .padding(.horizontal, PipSpacing.barHorizontal)
        .padding(.vertical, PipSpacing.barVertical)
        .frame(minWidth: 288, idealWidth: 420, maxWidth: .infinity, minHeight: 44)
        .background(PipSurfaceBackground(cornerRadius: PipRadius.large))
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.large, style: .continuous))
        .accessibilityElement(children: .contain)
        .accessibilityLabel(Text("Pip minimal operator bar"))
    }

    // MARK: Idle (3 interactive elements)

    private var idleContent: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            goalField
            profilePill
            startButton
        }
    }

    private var goalField: some View {
        TextField(
            "What should Pip do?",
            text: Binding(
                get: { store.state.goal },
                set: { store.send(.updateGoal($0)) }
            )
        )
        .textFieldStyle(.plain)
        .font(PipTypeRole.body.font(in: theme))
        .foregroundStyle(theme.palette.ink.swiftUIColor)
        .focused($goalFocused)
        .onSubmit { start() }
        .highPriorityGesture(
            TapGesture().onEnded {
                if !goalFocused {
                    store.send(.requestGoalEditing())
                    goalFocused = true
                }
            }
        )
        .onChange(of: goalFocused) { _, focused in
            if focused {
                store.send(.requestGoalEditing())
            }
        }
        .padding(.horizontal, PipSpacing.withinGroup)
        .padding(.vertical, 5)
        .background(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .fill(theme.palette.canvas.swiftUIColor.opacity(0.55))
        )
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .frame(minWidth: 190)
        .accessibilityLabel(Text("Goal"))
        .accessibilityHint(Text("Describe what Pip should do on this Mac."))
    }

    private var profilePill: some View {
        Button {
            store.send(.open(.l1))
        } label: {
            HStack(spacing: 4) {
                Image(systemName: "person.crop.circle")
                    .font(.system(size: 11))
                    .accessibilityHidden(true)
                Text(store.state.activeProfileName)
                    .font(PipTypeRole.metadata.font(in: theme))
                    .lineLimit(1)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 8, weight: .semibold))
                    .accessibilityHidden(true)
            }
            .foregroundStyle(theme.palette.ink.swiftUIColor)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(
                Capsule().fill(theme.palette.muted.swiftUIColor.opacity(0.12))
            )
        }
        .buttonStyle(.plain)
        .help("Active profile and quick controls")
        .accessibilityLabel(Text("Active profile \(store.state.activeProfileName)"))
        .accessibilityHint(Text("Opens quick controls at L1."))
    }

    private var startButton: some View {
        Button(action: start) {
            Text("Start")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
                .background(
                    Capsule().fill(theme.palette.accent.swiftUIColor)
                )
        }
        .buttonStyle(.plain)
        .keyboardShortcut(.return, modifiers: [.command])
        .accessibilityLabel(Text("Start"))
        .accessibilityHint(Text("Starts the described goal and returns focus to the target app."))
    }

    private func start() {
        goalFocused = false
        store.send(.start)
    }

    // MARK: Running (4 interactive elements)

    private var runningContent: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            statusStepChip
            pauseButton
            stopButton
            takeOverButton
        }
    }

    private var statusStepChip: some View {
        Button {
            store.send(.open(.l1))
        } label: {
            HStack(spacing: 7) {
                Circle()
                    .fill(theme.palette.recording.swiftUIColor)
                    .frame(width: 7, height: 7)
                    .accessibilityHidden(true)
                Text(store.state.statusVerb)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .lineLimit(1)
                Text(stepLabel)
                    .font(PipTypeRole.monospaced.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            .foregroundStyle(theme.palette.ink.swiftUIColor)
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(
                Capsule().fill(theme.palette.muted.swiftUIColor.opacity(0.12))
            )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text("Run status: \(store.state.statusVerb), \(stepLabel). Recording."))
        .accessibilityHint(Text("Opens quick controls at L1."))
    }

    private var stepLabel: String {
        if let index = store.state.currentStepIndex {
            return "Step \(index + 1)"
        }
        return "Step 1"
    }

    private var pauseButton: some View {
        Button {
            store.send(.pause)
        } label: {
            Label("Pause", systemImage: "pause.fill")
                .labelStyle(.iconOnly)
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .frame(width: 26, height: 22)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text("Pause"))
        .accessibilityHint(Text("Halts dispatch and keeps the current step selected."))
    }

    private var stopButton: some View {
        Button {
            store.send(.stop(reason: "Stop button"))
        } label: {
            Label("Stop", systemImage: "stop.fill")
                .labelStyle(.iconOnly)
                .font(.system(size: 11, weight: .bold))
                .foregroundStyle(theme.palette.danger.swiftUIColor)
                .frame(width: 26, height: 22)
        }
        .buttonStyle(.plain)
        .keyboardShortcut(".", modifiers: [.command])
        .accessibilityLabel(Text("Stop"))
        .accessibilityHint(Text("Stops the run immediately. Always reachable."))
    }

    private var takeOverButton: some View {
        Button {
            store.send(.takeOver)
        } label: {
            Label("Take Over", systemImage: "hand.raised.fill")
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text("Take Over"))
        .accessibilityHint(Text("Returns keyboard and mouse control to you."))
    }

    // MARK: Approval Required (3 interactive elements)

    private var approvalContent: some View {
        L0ApprovalPromptView(store: store)
    }

    // MARK: Paused (4 interactive elements)

    private var pausedContent: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Text("Paused")
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .accessibilityLabel(Text("Run paused"))
            Spacer(minLength: PipSpacing.withinGroup)
            barButton("Step", systemImage: "forward.frame.fill") {
                store.send(.stepOnce)
            }
            barButton("Resume", systemImage: "play.fill") {
                store.send(.resume)
            }
            barButton("Take Over", systemImage: "hand.raised.fill") {
                store.send(.takeOver)
            }
            barButton("Inspect", systemImage: "list.bullet.rectangle") {
                store.send(.open(.l2))
            }
        }
    }

    // MARK: Completed / Stopped (2 interactive elements)

    private var terminalContent: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            VStack(alignment: .leading, spacing: 1) {
                Text(store.state.phase == .completed ? "Completed" : "Stopped")
                    .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(terminalSummary)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .lineLimit(1)
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(Text(terminalSummary))
            Spacer(minLength: PipSpacing.withinGroup)
            barButton("Inspect", systemImage: "list.bullet.rectangle") {
                store.send(.open(.l2))
            }
            barButton("New Goal", systemImage: "plus") {
                store.send(.newGoal)
            }
        }
    }

    private var terminalSummary: String {
        let steps = store.state.steps.count
        let durationText: String
        if let ended = store.state.runEndedAtMS, let started = store.state.runStartedAtMS {
            durationText = "\(max(0, ended - started)) ms"
        } else {
            durationText = "duration unavailable"
        }
        if store.state.phase == .completed {
            let verdict = store.state.lastVerdict?.rawValue ?? "unknown"
            return "\(steps) step(s) · \(verdict) · \(durationText)"
        }
        return "Stopped · \(steps) step(s) · \(durationText)"
    }

    // MARK: Shared controls

    private func barButton(
        _ title: String,
        systemImage: String,
        action: @escaping () -> Void
    ) -> some View {
        Button(action: action) {
            Label(title, systemImage: systemImage)
                .font(PipTypeRole.metadata.font(in: theme))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
                .padding(.horizontal, 7)
                .padding(.vertical, 4)
                .background(
                    RoundedRectangle(cornerRadius: PipRadius.small, style: .continuous)
                        .fill(theme.palette.muted.swiftUIColor.opacity(0.10))
                )
        }
        .buttonStyle(.plain)
        .accessibilityLabel(Text(title))
    }
}

// MARK: - Approval prompt

/// Inline approval card at L0. It renders the exact destination and payload, the
/// bound target/payload hashes, schema version and rule summary, with a safe
/// expandable explanation. `Allow Once` mints an M0·1 ApprovalGrant; there is no
/// boolean path.
struct L0ApprovalPromptView: View {
    @ObservedObject var store: PipShellStore
    @Environment(\.pipTheme) private var theme
    @State private var detailExpanded = false

    var body: some View {
        if let presentation = store.state.approval {
            VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                HStack(spacing: 6) {
                    Image(systemName: "checkmark.shield")
                        .font(.system(size: 11, weight: .semibold))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                        .accessibilityHidden(true)
                    Text("Approval Required")
                        .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                    Spacer(minLength: 0)
                    Text("consequence rule")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                }

                VStack(alignment: .leading, spacing: 3) {
                    Text("Destination")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Text(presentation.destination)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                        .lineLimit(detailExpanded ? nil : 2)
                    Text("Payload")
                        .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Text(presentation.payload)
                        .font(PipTypeRole.monospaced.font(in: theme))
                        .foregroundStyle(theme.palette.ink.swiftUIColor)
                        .textSelection(.enabled)
                        .lineLimit(detailExpanded ? nil : 2)
                    if detailExpanded, let detail = presentation.safeDetail {
                        Text(detail)
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if detailExpanded {
                        PipMonoReadout(
                            "target hash \(presentation.boundTargetHash)",
                            accessibleLabel: "Full bound target hash"
                        )
                        PipMonoReadout(
                            "payload hash \(presentation.boundPayloadHash)",
                            accessibleLabel: "Full bound payload hash"
                        )
                    }
                    PipMonoReadout(
                        "target \(String(presentation.boundTargetHash.prefix(12)))… · "
                            + "payload \(String(presentation.boundPayloadHash.prefix(12)))… · "
                            + "schema \(presentation.schemaVersion)",
                        accessibleLabel: "Bound target and payload hashes, schema \(presentation.schemaVersion)"
                    )
                    Text("\(presentation.ruleId) · \(presentation.policyVersion) · \(presentation.ruleSummary)")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }

                HStack(spacing: PipSpacing.withinGroup) {
                    Button {
                        detailExpanded.toggle()
                    } label: {
                        Text(detailExpanded ? "Hide exact detail" : "Show exact detail")
                            .font(PipTypeRole.metadata.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(Text(
                        detailExpanded ? "Hide exact destination and payload detail"
                            : "Show full destination and payload"
                    ))

                    Spacer(minLength: 0)

                    Button {
                        store.send(.deny(reason: "Denied at the L0 approval prompt"))
                    } label: {
                        Text("Deny")
                            .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(
                                Capsule().fill(theme.palette.muted.swiftUIColor.opacity(0.14))
                            )
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(Text("Deny"))
                    .accessibilityHint(Text("Rejects this proposed action."))

                    Button {
                        allowOnce(presentation)
                    } label: {
                        Text("Allow Once")
                            .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                            .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(theme.palette.accent.swiftUIColor))
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(Text("Allow Once"))
                    .accessibilityHint(Text(
                        "Approves exactly this destination and payload for one dispatch."
                    ))
                }
            }
            .padding(PipSpacing.withinGroup)
            .background(
                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                    .fill(theme.palette.warning.swiftUIColor.opacity(0.08))
            )
            .overlay(
                RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                    .stroke(theme.palette.warning.swiftUIColor.opacity(0.35), lineWidth: 1)
            )
            .accessibilityElement(children: .contain)
            .accessibilityLabel(Text(
                "Approval required. Destination \(presentation.destination). "
                    + "Payload \(presentation.payload)."
            ))
        }
    }

    private func allowOnce(_ presentation: ApprovalPresentation) {
        do {
            let grantId = "grant_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24)
            let decision = try ApprovalGrantMinter.allowOnce(
                presentation,
                nowMS: PipShellClock.monotonicMS(),
                grantId: String(grantId)
            )
            store.send(.allowOnce(decision))
        } catch {
            store.send(.notice("Approval was not minted: \(error)"))
        }
    }
}
