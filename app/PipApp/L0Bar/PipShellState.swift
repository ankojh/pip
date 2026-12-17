// The whole L0–L2 shell state machine (M1·1).
//
// `PipShellState` is a pure value; `PipShellReducer` is a pure function over it and
// returns explicit effects for the AppKit host (focus, panel resize, dispatch
// gating). That split lets Swift XCTest prove state transitions, minimalism and
// replay review without a window server.
//
// Boundary honesty: M1 has no actuator. Effects such as `releaseHeldInput` and
// `cancelInFlight` are requests the native host must honor; M3·2 owns the measured
// Stop/Take Over dispatch boundary. Nothing in this file posts desktop input.

import Combine
import Foundation
import PipSchema

public enum PipShellClock {
    public static func monotonicMS() -> Int {
        Int((ProcessInfo.processInfo.systemUptime * 1_000).rounded())
    }
}

public struct PipShellNotice: Equatable, Identifiable {
    public let message: String
    public let isUnavailable: Bool

    public var id: String { message }

    public init(message: String, isUnavailable: Bool = false) {
        self.message = message
        self.isUnavailable = isUnavailable
    }
}

public struct PipShellState: Equatable {
    public var phase: PipRunPhase
    public var goal: String
    public var depth: PipDepth
    public var isPaused: Bool
    public var singleStepOnly: Bool
    public var activeProfileName: String
    public var activeModelName: String
    public var mode: PipExecutionMode
    public var perception: PipPerceptionMode
    public var reasoningEffort: PipReasoningEffort
    public var actionBudget: Int
    public var recordingDepth: PipRecordingDepth
    public var l3Stage: ConfigStage
    public var imageLayer: L2ImageLayer
    public var steps: [L2StepPresentation]
    public var selectedStepId: String?
    public var approval: ApprovalPresentation?
    public var notice: PipShellNotice?
    public var replayRunId: String?
    public var reviewingReplay: Bool
    public var runStartedAtMS: Int?
    public var runEndedAtMS: Int?
    public var lastVerdict: OutcomeVerdict?
    public var statusVerb: String
    public var currentStepIndex: Int?
    public var availableExecutionModes: Set<PipExecutionMode>
    public var availableModels: [String]
    public var sideToolsEnabled: Bool

    public init(
        phase: PipRunPhase = .idle,
        goal: String = "",
        depth: PipDepth = .l0,
        isPaused: Bool = false,
        singleStepOnly: Bool = false,
        activeProfileName: String = "Default",
        activeModelName: String = "unloaded",
        mode: PipExecutionMode = .observe,
        perception: PipPerceptionMode = .pixelsOnly,
        reasoningEffort: PipReasoningEffort = .medium,
        actionBudget: Int = 20,
        recordingDepth: PipRecordingDepth = .minimal,
        l3Stage: ConfigStage = .perception,
        imageLayer: L2ImageLayer = .raw,
        steps: [L2StepPresentation] = [],
        selectedStepId: String? = nil,
        approval: ApprovalPresentation? = nil,
        notice: PipShellNotice? = nil,
        replayRunId: String? = nil,
        reviewingReplay: Bool = false,
        runStartedAtMS: Int? = nil,
        runEndedAtMS: Int? = nil,
        lastVerdict: OutcomeVerdict? = nil,
        statusVerb: String = "Ready",
        currentStepIndex: Int? = nil,
        availableExecutionModes: Set<PipExecutionMode> = [.observe],
        availableModels: [String] = [],
        sideToolsEnabled: Bool = false
    ) {
        self.phase = phase
        self.goal = goal
        self.depth = depth
        self.isPaused = isPaused
        self.singleStepOnly = singleStepOnly
        self.activeProfileName = activeProfileName
        self.activeModelName = activeModelName
        self.mode = mode
        self.perception = perception
        self.reasoningEffort = reasoningEffort
        self.actionBudget = actionBudget
        self.recordingDepth = recordingDepth
        self.l3Stage = l3Stage
        self.imageLayer = imageLayer
        self.steps = steps
        self.selectedStepId = selectedStepId
        self.approval = approval
        self.notice = notice
        self.replayRunId = replayRunId
        self.reviewingReplay = reviewingReplay
        self.runStartedAtMS = runStartedAtMS
        self.runEndedAtMS = runEndedAtMS
        self.lastVerdict = lastVerdict
        self.statusVerb = statusVerb
        self.currentStepIndex = currentStepIndex
        self.availableExecutionModes = availableExecutionModes
        self.availableModels = availableModels
        self.sideToolsEnabled = sideToolsEnabled
    }

    public var selectedStepPresentation: L2StepPresentation? {
        guard let selectedStepId else { return nil }
        return steps.first { $0.stepId == selectedStepId }
    }

    public var isActiveRun: Bool {
        phase == .running || phase == .paused || phase == .approvalRequired
    }

    public var l1Model: L1QuickControlsModel {
        L1QuickControlsModel(
            profileName: activeProfileName,
            modelName: activeModelName,
            mode: mode,
            perception: perception,
            reasoningEffort: reasoningEffort,
            actionBudget: actionBudget
        )
    }

    /// L0 element count, derived from the same audit the view renders.
    public var l0Audit: L0ElementAuditResult {
        L0ElementAudit.audit(phase)
    }
}

public enum PipShellAction: Equatable {
    case updateGoal(String)
    case requestGoalEditing
    case start
    case pause
    case resume
    case stepOnce
    case takeOver
    case stop(reason: String)
    case requestApproval(ApprovalPresentation)
    case allowOnce(ApprovalDecision)
    case deny(reason: String)
    case dismissApproval
    case newGoal
    case shortcut(PipShortcut)
    case open(PipDepth)
    case escape
    case selectStep(String)
    case setImageLayer(L2ImageLayer)
    case setRecordingDepth(PipRecordingDepth)
    case stageJump(L2StageChip)
    case selectL3Stage(ConfigStage)
    case deepAction(L2DeepAction, stepId: String)
    case setProfile(name: String, model: String)
    case setMode(PipExecutionMode)
    case setPerception(PipPerceptionMode)
    case setReasoningEffort(PipReasoningEffort)
    case setActionBudget(Int)
    case applyReplay(PipReplaySnapshot)
    case complete(verdict: OutcomeVerdict)
    case notice(String)
    case dismissNotice
    case clearGoal
    case recordStep(L2StepPresentation)
    case updateStatusVerb(String)
    case setAvailableModels([String])
    case configureLiveCapabilities(executionModes: Set<PipExecutionMode>, sideToolsEnabled: Bool)
}

public enum PipShellEffect: Equatable {
    case beginGoalEditing
    case endGoalEditing(restoreTargetFocus: Bool)
    case resizePanel(PipDepth)
    case fitPanelToContent
    case holdDispatch
    case resumeDispatchWithFreshObservation
    case stepOnce
    case releaseHeldInput
    case cancelInFlight
    case focusApprovalCard
    case dispatchApproved(ApprovalGrant)
    case denyDispatch
    case returnToIdle
}

public enum PipShellReducer {
    /// Pure transition. `nowMS` is injected so tests are deterministic.
    public static func reduce(
        _ state: inout PipShellState,
        _ action: PipShellAction,
        nowMS: Int
    ) -> [PipShellEffect] {
        switch action {
        case .updateGoal(let goal):
            guard state.phase == .idle, !state.reviewingReplay else {
                return notice(&state, "The goal field is only editable while Idle.", unavailable: false)
            }
            state.goal = goal
            return []

        case .requestGoalEditing:
            guard state.phase == .idle, !state.reviewingReplay else { return [] }
            return [.beginGoalEditing]

        case .clearGoal:
            guard state.phase == .idle else { return [] }
            state.goal = ""
            return []

        case .start:
            guard !state.reviewingReplay else {
                return notice(
                    &state,
                    "This is a read-only practice replay. Starting a live run is disabled.",
                    unavailable: true
                )
            }
            guard state.phase == .idle else {
                return notice(&state, "Start is only available from Idle.", unavailable: false)
            }
            guard !state.goal.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                return notice(&state, "Enter a goal before starting.", unavailable: false)
            }
            state.phase = .running
            state.depth = .l0
            state.isPaused = false
            state.singleStepOnly = false
            state.runStartedAtMS = nowMS
            state.runEndedAtMS = nil
            state.currentStepIndex = state.steps.count
            state.statusVerb = "Observing"
            state.notice = nil
            return [.endGoalEditing(restoreTargetFocus: true), .resizePanel(.l0)]

        case .pause:
            guard state.phase == .running else {
                return notice(&state, "Pause applies only while the run is active.", unavailable: false)
            }
            state.phase = .paused
            state.isPaused = true
            state.statusVerb = "Paused"
            return [.holdDispatch]

        case .resume:
            guard !state.reviewingReplay else {
                return notice(
                    &state,
                    "Practice replay is read-only. Resume does not start a live run.",
                    unavailable: true
                )
            }
            guard state.phase == .paused else {
                return notice(&state, "Resume is only available from Paused.", unavailable: false)
            }
            state.phase = .running
            state.isPaused = false
            state.singleStepOnly = false
            state.statusVerb = "Observing"
            return [.resumeDispatchWithFreshObservation]

        case .stepOnce:
            guard !state.reviewingReplay else {
                return notice(
                    &state,
                    "Practice replay is read-only. Step does not dispatch anything.",
                    unavailable: true
                )
            }
            guard state.phase == .paused else {
                return notice(&state, "Step is only available from Paused.", unavailable: false)
            }
            state.phase = .running
            state.isPaused = false
            state.singleStepOnly = true
            state.statusVerb = "Executing one step"
            return [.stepOnce]

        case .takeOver:
            guard !state.reviewingReplay else {
                return notice(
                    &state,
                    "Practice replay is read-only; there is no live control to take over.",
                    unavailable: true
                )
            }
            guard state.isActiveRun else {
                return notice(&state, "Nothing is running to take over.", unavailable: false)
            }
            let hadApproval = state.approval != nil
            state.phase = .paused
            state.isPaused = true
            state.singleStepOnly = false
            state.approval = nil
            state.statusVerb = "Paused — control is yours"
            state.notice = PipShellNotice(message: "Take Over: keyboard and mouse control are yours.")
            var effects: [PipShellEffect] = [.releaseHeldInput, .fitPanelToContent]
            if hadApproval { effects.append(.denyDispatch) }
            return effects

        case .stop(let reason):
            guard !state.reviewingReplay else {
                return notice(
                    &state,
                    "Practice replay is read-only; there is no live run to stop.",
                    unavailable: true
                )
            }
            guard state.isActiveRun else {
                return notice(&state, "Nothing is running to stop.", unavailable: false)
            }
            state.phase = .stopped
            state.isPaused = false
            state.singleStepOnly = false
            state.approval = nil
            state.runEndedAtMS = nowMS
            state.statusVerb = "Stopped"
            state.notice = PipShellNotice(message: "Stopped: \(reason)")
            return [.releaseHeldInput, .cancelInFlight, .fitPanelToContent]

        case .requestApproval(let presentation):
            guard state.phase == .running || state.phase == .paused else {
                return notice(&state, "Approval is only shown for an active run.", unavailable: false)
            }
            state.phase = .approvalRequired
            state.isPaused = true
            state.approval = presentation
            state.statusVerb = "Waiting for approval"
            return [.holdDispatch, .focusApprovalCard, .fitPanelToContent]

        case .allowOnce(let decision):
            return allowOnce(&state, decision: decision, nowMS: nowMS)

        case .deny(let reason):
            guard state.phase == .approvalRequired, state.approval != nil else {
                return notice(&state, "There is no approval prompt to deny.", unavailable: false)
            }
            state.phase = .paused
            state.isPaused = true
            state.approval = nil
            state.statusVerb = "Paused"
            state.notice = PipShellNotice(message: "Denied: \(reason)")
            return [.denyDispatch, .fitPanelToContent]

        case .dismissApproval:
            guard state.phase == .approvalRequired else { return [] }
            state.phase = .paused
            state.isPaused = true
            state.approval = nil
            state.statusVerb = "Paused"
            state.notice = PipShellNotice(message: "Approval dismissed. No action was dispatched.")
            return [.denyDispatch, .fitPanelToContent]

        case .newGoal:
            let retainedProfile = (
                state.activeProfileName,
                state.activeModelName,
                state.mode,
                state.perception,
                state.reasoningEffort,
                state.actionBudget,
                state.availableExecutionModes,
                state.availableModels,
                state.sideToolsEnabled
            )
            state = PipShellState(
                activeProfileName: retainedProfile.0,
                activeModelName: retainedProfile.1,
                mode: retainedProfile.2,
                perception: retainedProfile.3,
                reasoningEffort: retainedProfile.4,
                actionBudget: retainedProfile.5,
                availableExecutionModes: retainedProfile.6,
                availableModels: retainedProfile.7,
                sideToolsEnabled: retainedProfile.8
            )
            return [.returnToIdle, .resizePanel(.l0)]

        case .shortcut(let shortcut):
            return reduceShortcut(&state, shortcut: shortcut, nowMS: nowMS)

        case .open(let depth):
            state.depth = depth
            if depth == .l3 {
                // The L3 inspector owns the catalog; opening it is not a failure.
                state.notice = nil
            }
            return [.resizePanel(state.depth)]

        case .escape:
            return reduceShortcut(&state, shortcut: .escape, nowMS: nowMS)

        case .selectStep(let stepId):
            guard state.steps.contains(where: { $0.stepId == stepId }) else {
                return notice(&state, "That step is not part of this run.", unavailable: false)
            }
            state.selectedStepId = stepId
            return []

        case .setImageLayer(let layer):
            state.imageLayer = layer
            return []

        case .setRecordingDepth(let depth):
            guard !state.reviewingReplay else {
                return notice(
                    &state,
                    "Replay review is read-only; recording depth applies to future live steps.",
                    unavailable: true
                )
            }
            state.recordingDepth = depth
            state.notice = PipShellNotice(message: PipRecordingDepth.futureOnlyNote)
            return []

        case .stageJump(let chip):
            state.depth = .l3
            state.l3Stage = chip.catalogStage
            state.notice = nil
            return [.resizePanel(.l3)]

        case .selectL3Stage(let stage):
            state.l3Stage = stage
            return []

        case .deepAction(let deepAction, let stepId):
            guard let step = state.steps.first(where: { $0.stepId == stepId }) else {
                return notice(&state, "That step is not part of this run.", unavailable: false)
            }
            let availability = L2DeepActionPolicy.availability(for: deepAction, step: step)
            guard availability.enabled else {
                return notice(
                    &state,
                    availability.reason ?? "Unavailable for this step.",
                    unavailable: true
                )
            }
            let message: String
            switch deepAction {
            case .forkFromStep:
                message = "Fork from step is queued for the M1·3 fork contract. "
                    + "No model call ran and no desktop effect was attempted."
            case .predictOnly:
                message = "Predict-only wiring lands with M1·3. "
                    + "No model call ran and no desktop effect was attempted."
            }
            state.notice = PipShellNotice(message: message)
            return []

        case .setProfile(let name, let model):
            guard canEditSettings(state) else {
                return settingsLocked(&state)
            }
            state.activeProfileName = name
            state.activeModelName = model
            return []

        case .setMode(let mode):
            guard canEditSettings(state) else { return settingsLocked(&state) }
            if !state.availableExecutionModes.contains(mode) {
                if let reason = mode.unavailableReason {
                    return notice(&state, reason, unavailable: true)
                }
            }
            state.mode = mode
            state.notice = nil
            return []

        case .setPerception(let perception):
            guard canEditSettings(state) else { return settingsLocked(&state) }
            if let reason = perception.unavailableReason {
                return notice(&state, reason, unavailable: true)
            }
            state.perception = perception
            return []

        case .setReasoningEffort(let effort):
            guard canEditSettings(state) else { return settingsLocked(&state) }
            if let reason = effort.unavailableReason {
                return notice(&state, reason, unavailable: true)
            }
            state.reasoningEffort = effort
            return []

        case .setActionBudget(let budget):
            guard canEditSettings(state) else { return settingsLocked(&state) }
            state.actionBudget = min(max(budget, 1), 200)
            return []

        case .applyReplay(let snapshot):
            state.reviewingReplay = true
            state.replayRunId = snapshot.runId
            state.steps = snapshot.steps
            state.selectedStepId = snapshot.steps.first?.stepId
            state.depth = .l2
            state.recordingDepth = snapshot.recordingDepth
            state.approval = nil
            state.singleStepOnly = false
            state.goal = ""
            state.runStartedAtMS = nil
            state.runEndedAtMS = nil
            state.lastVerdict = snapshot.steps.first?.verdict
            switch snapshot.terminalStatus {
            case "completed":
                state.phase = .completed
                state.isPaused = false
            case "stopped", "failed", "cancelled":
                state.phase = .stopped
                state.isPaused = false
            default:
                state.phase = .paused
                state.isPaused = true
            }
            state.statusVerb = "Replay review (read-only)"
            state.notice = PipShellNotice(
                message: "Practice replay loaded from the M0·3 evidence store. Review only — "
                    + "no live capture or dispatch."
            )
            return [.resizePanel(.l2)]

        case .complete(let verdict):
            guard state.phase == .running || state.phase == .paused else {
                return notice(&state, "Nothing is running to complete.", unavailable: false)
            }
            state.lastVerdict = verdict
            if state.singleStepOnly {
                state.phase = .paused
                state.isPaused = true
                state.singleStepOnly = false
                state.statusVerb = "Paused after one step"
                return [.holdDispatch, .fitPanelToContent]
            }
            state.phase = .completed
            state.isPaused = false
            state.singleStepOnly = false
            state.runEndedAtMS = nowMS
            state.statusVerb = "Completed"
            return [.fitPanelToContent]

        case .notice(let message):
            state.notice = PipShellNotice(message: message)
            return []

        case .dismissNotice:
            state.notice = nil
            return []

        case .recordStep(let step):
            if let existingIndex = state.steps.firstIndex(where: { $0.stepId == step.stepId }) {
                state.steps[existingIndex] = step
            } else {
                state.steps.append(step)
            }
            state.selectedStepId = step.stepId
            state.currentStepIndex = step.index
            return []

        case .updateStatusVerb(let verb):
            state.statusVerb = verb
            return []

        case .setAvailableModels(let models):
            state.availableModels = models
            return []

        case .configureLiveCapabilities(let executionModes, let sideToolsEnabled):
            state.availableExecutionModes = executionModes
            state.sideToolsEnabled = sideToolsEnabled
            return []
        }
    }

    // MARK: - Helpers

    private static func reduceShortcut(
        _ state: inout PipShellState,
        shortcut: PipShortcut,
        nowMS: Int
    ) -> [PipShellEffect] {
        var ladder = PipKeyboardLadder(
            depth: state.depth,
            selectedStepId: state.selectedStepId,
            isPaused: state.isPaused
        )
        let outcome = ladder.handle(shortcut)
        state.depth = ladder.depth
        state.selectedStepId = ladder.selectedStepId
        state.isPaused = ladder.isPaused

        switch outcome {
        case .stopRequested:
            return reduce(&state, .stop(reason: "Emergency stop shortcut"), nowMS: nowMS)
        case .depthChanged(_, _, let notice):
            if let notice {
                // Depth changes are navigational, not failures. The L3 inspector is
                // fully wired, so its entry notice is informational.
                state.notice = PipShellNotice(message: notice, isUnavailable: false)
            } else if state.notice?.isUnavailable == true {
                state.notice = nil
            }
            return [.resizePanel(state.depth)]
        case .unavailable(let surface, let reason):
            state.notice = PipShellNotice(
                message: "\(surface) unavailable: \(reason)",
                isUnavailable: true
            )
            return []
        case .unchanged(_, let notice):
            if let notice {
                state.notice = PipShellNotice(message: notice)
            }
            return []
        }
    }

    private static func allowOnce(
        _ state: inout PipShellState,
        decision: ApprovalDecision,
        nowMS: Int
    ) -> [PipShellEffect] {
        switch decision {
        case .deny(let reason):
            return reduce(&state, .deny(reason: reason), nowMS: nowMS)
        case .allowOnce(let grant):
            guard state.phase == .approvalRequired, let presentation = state.approval else {
                return notice(&state, "There is no approval prompt to allow.", unavailable: false)
            }
            guard matches(grant: grant, presentation: presentation) else {
                return notice(
                    &state,
                    "Approval does not match the displayed destination, payload or identity. "
                        + "Nothing was dispatched.",
                    unavailable: true
                )
            }
            state.phase = .running
            state.isPaused = false
            state.approval = nil
            state.statusVerb = "Approved once"
            state.notice = PipShellNotice(message: "Allowed once for this exact dispatch.")
            return [.dispatchApproved(grant), .fitPanelToContent]
        }
    }

    /// Native and engine gates still revalidate; this is the UI's own binding check.
    public static func matches(
        grant: ApprovalGrant,
        presentation: ApprovalPresentation
    ) -> Bool {
        grant.proposalId == presentation.proposalId
            && grant.observationId == presentation.observationId
            && grant.observationHash == presentation.observationHash
            && grant.sessionId == presentation.sessionId
            && grant.generation == presentation.generation
            && grant.boundTargetHash == presentation.boundTargetHash
            && grant.boundPayloadHash == presentation.boundPayloadHash
            && grant.dispatchId == presentation.dispatchId
            && grant.scope == ApprovalPresentation.scopeSingleDispatch
            && grant.displayedContentFingerprint == presentation.displayedContentFingerprint
    }

    private static func canEditSettings(_ state: PipShellState) -> Bool {
        state.phase != .running && state.phase != .approvalRequired
    }

    private static func settingsLocked(_ state: inout PipShellState) -> [PipShellEffect] {
        notice(
            &state,
            "Settings cannot change during an active step. Pause or finish the run first.",
            unavailable: false
        )
    }

    private static func notice(
        _ state: inout PipShellState,
        _ message: String,
        unavailable: Bool
    ) -> [PipShellEffect] {
        state.notice = PipShellNotice(message: message, isUnavailable: unavailable)
        return []
    }
}

/// Observable shell store used by the SwiftUI surfaces and the AppKit host.
///
/// The store is intentionally not actor-isolated: every caller in the M1 shell is the
/// main thread (SwiftUI body, AppKit host), and keeping it nonisolated lets the pure
/// reducer tests run without actor hops. Do not call it from a background queue.
public final class PipShellStore: ObservableObject {
    @Published public private(set) var state: PipShellState
    /// Optional host hook invoked after every transition. SwiftUI buttons call
    /// `send` directly, so this is how AppKit focus and panel sizing still happen.
    public var effectHandler: (([PipShellEffect]) -> Void)?
    /// Optional host hook invoked after every transition with `(action, previousState, newState)`.
    public var onAction: ((PipShellAction, PipShellState, PipShellState) -> Void)?
    /// Optional host hook for opening L4 Side Tools from L1 when enabled.
    public var onOpenSideTools: (() -> Void)?
    private let clock: () -> Int

    public init(
        state: PipShellState = PipShellState(),
        clock: @escaping () -> Int = PipShellClock.monotonicMS
    ) {
        self.state = state
        self.clock = clock
    }

    @discardableResult
    public func send(_ action: PipShellAction) -> [PipShellEffect] {
        let previous = state
        var next = state
        let effects = PipShellReducer.reduce(&next, action, nowMS: clock())
        state = next
        effectHandler?(effects)
        onAction?(action, previous, next)
        return effects
    }

    public var l1Model: L1QuickControlsModel {
        state.l1Model
    }

    /// Decode the M0·3 replay fixture and enter the read-only practice path.
    @discardableResult
    public func loadReplayFixture(_ data: Data) throws -> PipReplayFixture {
        let fixture = try ReplayFeedAdapter.decode(data)
        let snapshot = try ReplayFeedAdapter.snapshot(from: fixture)
        send(.applyReplay(snapshot))
        return fixture
    }
}
