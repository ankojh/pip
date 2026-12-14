import Foundation
import XCTest
import PipSchema
@testable import PipShell

final class PipShellStateTests: XCTestCase {
    func testStartRequiresAGoalAndRequestsTargetFocusReturn() {
        var state = PipShellState()
        var effects = PipShellReducer.reduce(&state, .start, nowMS: 5_000)
        XCTAssertEqual(state.phase, .idle)
        XCTAssertEqual(effects, [])
        XCTAssertNotNil(state.notice)

        effects = PipShellReducer.reduce(&state, .updateGoal("Open the report"), nowMS: 5_000)
        XCTAssertEqual(effects, [])
        effects = PipShellReducer.reduce(&state, .start, nowMS: 5_000)
        XCTAssertEqual(state.phase, .running)
        XCTAssertEqual(state.depth, .l0)
        XCTAssertFalse(state.isPaused)
        XCTAssertEqual(
            effects,
            [.endGoalEditing(restoreTargetFocus: true), .resizePanel(.l0)]
        )
    }

    func testPauseStepAndResumeTransitions() {
        var state = PipShellState(phase: .running, goal: "Open the report")
        var effects = PipShellReducer.reduce(&state, .pause, nowMS: 1_000)
        XCTAssertEqual(state.phase, .paused)
        XCTAssertTrue(state.isPaused)
        XCTAssertEqual(effects, [.holdDispatch])

        effects = PipShellReducer.reduce(&state, .stepOnce, nowMS: 1_100)
        XCTAssertEqual(state.phase, .running)
        XCTAssertTrue(state.singleStepOnly)
        XCTAssertEqual(effects, [.stepOnce])

        _ = PipShellReducer.reduce(&state, .pause, nowMS: 1_200)
        effects = PipShellReducer.reduce(&state, .resume, nowMS: 1_300)
        XCTAssertEqual(state.phase, .running)
        XCTAssertEqual(effects, [.resumeDispatchWithFreshObservation])
    }

    func testStepModePausesAfterOneVerifiedStep() {
        var state = PipShellState(phase: .paused, goal: "Open the report")
        _ = PipShellReducer.reduce(&state, .stepOnce, nowMS: 1_000)
        XCTAssertTrue(state.singleStepOnly)
        XCTAssertEqual(state.phase, .running)

        let effects = PipShellReducer.reduce(
            &state,
            .complete(verdict: .confirmed),
            nowMS: 2_000
        )
        XCTAssertEqual(state.phase, .paused)
        XCTAssertTrue(state.isPaused)
        XCTAssertFalse(state.singleStepOnly)
        XCTAssertEqual(state.lastVerdict, .confirmed)
        XCTAssertEqual(effects, [.holdDispatch, .fitPanelToContent])
    }

    func testTakeOverPausesAndReleasesHeldInput() {
        var state = PipShellState(phase: .running, goal: "Open the report")
        let effects = PipShellReducer.reduce(&state, .takeOver, nowMS: 2_000)
        XCTAssertEqual(state.phase, .paused)
        XCTAssertTrue(state.isPaused)
        XCTAssertTrue(effects.contains(.releaseHeldInput))
        XCTAssertNil(state.approval)
    }

    func testFocusDrawerDoesNotBlockEmergencyStop() {
        let step = PipTestSupport.step()
        var state = PipShellState(
            phase: .running,
            goal: "Open the report",
            depth: .l2,
            steps: [step],
            selectedStepId: step.stepId,
            runStartedAtMS: 1_000,
            currentStepIndex: 0
        )
        let effects = PipShellReducer.reduce(&state, .shortcut(.stop), nowMS: 2_000)
        XCTAssertEqual(state.phase, .stopped)
        XCTAssertEqual(state.depth, .l2)
        XCTAssertEqual(state.selectedStepId, step.stepId)
        XCTAssertTrue(effects.contains(.releaseHeldInput))
        XCTAssertTrue(effects.contains(.cancelInFlight))
        XCTAssertEqual(state.runEndedAtMS, 2_000)
    }

    func testEscapePeelsL2ToL1ToL0PreservingSelectedStepAndPauseState() {
        let step = PipTestSupport.step()
        var state = PipShellState(
            phase: .paused,
            depth: .l2,
            isPaused: true,
            steps: [step],
            selectedStepId: step.stepId
        )
        _ = PipShellReducer.reduce(&state, .escape, nowMS: 1_000)
        XCTAssertEqual(state.depth, .l1)
        XCTAssertEqual(state.selectedStepId, step.stepId)
        XCTAssertTrue(state.isPaused)

        _ = PipShellReducer.reduce(&state, .escape, nowMS: 1_000)
        XCTAssertEqual(state.depth, .l0)
        XCTAssertEqual(state.selectedStepId, step.stepId)
        XCTAssertTrue(state.isPaused)

        _ = PipShellReducer.reduce(&state, .open(.l2), nowMS: 1_000)
        XCTAssertEqual(state.depth, .l2)
        XCTAssertEqual(state.selectedStepId, step.stepId)
        XCTAssertTrue(state.isPaused)
    }

    func testApprovalOnlyAcceptsAMatchingGrant() throws {
        let presentation = try PipTestSupport.approvalPresentation()
        var state = PipShellState(phase: .running, goal: "Email Alice")
        _ = PipShellReducer.reduce(&state, .requestApproval(presentation), nowMS: 1_100)
        XCTAssertEqual(state.phase, .approvalRequired)
        XCTAssertTrue(state.isPaused)

        let grant = try presentation.mintGrant(nowMS: 1_200, grantId: "grant_shell_1")
        let effects = PipShellReducer.reduce(
            &state,
            .allowOnce(.allowOnce(grant)),
            nowMS: 1_200
        )
        XCTAssertEqual(state.phase, .running)
        XCTAssertNil(state.approval)
        XCTAssertTrue(effects.contains(.dispatchApproved(grant)))

        let other = try PipTestSupport.approvalPresentation(
            targetHash: PipTestSupport.repeatedHex("f")
        )
        _ = PipShellReducer.reduce(&state, .requestApproval(presentation), nowMS: 1_300)
        let mismatched = try other.mintGrant(nowMS: 1_400, grantId: "grant_shell_2")
        let rejectedEffects = PipShellReducer.reduce(
            &state,
            .allowOnce(.allowOnce(mismatched)),
            nowMS: 1_400
        )
        XCTAssertEqual(state.phase, .approvalRequired)
        XCTAssertEqual(rejectedEffects, [])
        XCTAssertTrue(state.notice?.isUnavailable ?? false)
    }

    func testDenyPausesAndClearsThePrompt() throws {
        let presentation = try PipTestSupport.approvalPresentation()
        var state = PipShellState(phase: .running, goal: "Email Alice")
        _ = PipShellReducer.reduce(&state, .requestApproval(presentation), nowMS: 1_000)
        let effects = PipShellReducer.reduce(
            &state,
            .deny(reason: "not this message"),
            nowMS: 1_100
        )
        XCTAssertEqual(state.phase, .paused)
        XCTAssertNil(state.approval)
        XCTAssertEqual(effects, [.denyDispatch, .fitPanelToContent])
    }

    func testReplayReviewIsReadOnlyAndBlocksLiveStart() throws {
        let fixture = try ReplayFeedAdapter.loadGolden(relativeTo: #filePath)
        let snapshot = try ReplayFeedAdapter.snapshot(from: fixture)
        var state = PipShellState()
        let effects = PipShellReducer.reduce(&state, .applyReplay(snapshot), nowMS: 1_000)
        XCTAssertTrue(state.reviewingReplay)
        XCTAssertEqual(state.replayRunId, "run_golden")
        XCTAssertEqual(state.depth, .l2)
        XCTAssertEqual(state.recordingDepth, .minimal)
        XCTAssertEqual(state.selectedStepId, "step_golden")
        XCTAssertTrue(effects.contains(.resizePanel(.l2)))

        _ = PipShellReducer.reduce(&state, .start, nowMS: 2_000)
        XCTAssertTrue(state.reviewingReplay)
        XCTAssertEqual(state.phase, .paused)
        XCTAssertTrue(state.notice?.isUnavailable ?? false)
    }

    func testRecordingDepthAppliesToFutureStepsOnly() {
        var state = PipShellState()
        _ = PipShellReducer.reduce(&state, .setRecordingDepth(.deep), nowMS: 1_000)
        XCTAssertEqual(state.recordingDepth, .deep)
        XCTAssertEqual(state.notice?.message ?? "", PipRecordingDepth.futureOnlyNote)
    }

    func testSettingsCannotChangeMidStep() {
        var state = PipShellState(phase: .running, goal: "Open the report", mode: .observe)
        _ = PipShellReducer.reduce(&state, .setMode(.auto), nowMS: 1_000)
        XCTAssertEqual(state.mode, .observe)
        XCTAssertNotNil(state.notice)
    }

    func testUnbuiltExecutionModesAreRejectedWithTheirMilestone() {
        var state = PipShellState()
        XCTAssertEqual(state.mode, .observe)
        _ = PipShellReducer.reduce(&state, .setMode(.step), nowMS: 1_000)
        XCTAssertEqual(state.mode, .observe)
        XCTAssertTrue(state.notice?.message.contains("M2") ?? false)
        XCTAssertTrue(state.notice?.isUnavailable ?? false)
        _ = PipShellReducer.reduce(&state, .setMode(.auto), nowMS: 1_100)
        XCTAssertEqual(state.mode, .observe)
        XCTAssertTrue(state.notice?.message.contains("M3") ?? false)
    }

    func testReasoningOffIsRejectedRatherThanMasqueradingAsBuilt() {
        var state = PipShellState()
        _ = PipShellReducer.reduce(&state, .setReasoningEffort(.off), nowMS: 1_000)
        XCTAssertEqual(state.reasoningEffort, .medium)
        XCTAssertTrue(state.notice?.isUnavailable ?? false)
    }

    func testNewGoalReturnsToIdleButKeepsProfileSettings() {
        var state = PipShellState(
            phase: .completed,
            goal: "Open the report",
            activeProfileName: "Work",
            mode: .observe,
            actionBudget: 40,
            steps: [PipTestSupport.step()]
        )
        let effects = PipShellReducer.reduce(&state, .newGoal, nowMS: 1_000)
        XCTAssertEqual(state.phase, .idle)
        XCTAssertEqual(state.goal, "")
        XCTAssertEqual(state.depth, .l0)
        XCTAssertEqual(state.activeProfileName, "Work")
        XCTAssertEqual(state.mode, .observe)
        XCTAssertEqual(state.actionBudget, 40)
        XCTAssertTrue(state.steps.isEmpty)
        XCTAssertTrue(effects.contains(.returnToIdle))
    }
}

final class PipShellStoreTests: XCTestCase {
    func testStoreForwardsEffectsToTheHostHandler() {
        let store = PipShellStore(clock: { 7 })
        var batches: [[PipShellEffect]] = []
        store.effectHandler = { batches.append($0) }
        store.send(.updateGoal("Open the report"))
        store.send(.start)
        XCTAssertEqual(batches.count, 2)
        XCTAssertEqual(batches[0], [])
        XCTAssertEqual(
            batches[1],
            [.endGoalEditing(restoreTargetFocus: true), .resizePanel(.l0)]
        )
    }

    func testStorePublishesReducerStateAndLoadsTheReplayFixture() throws {
        let store = PipShellStore(clock: { 42 })
        store.send(.updateGoal("Open the report"))
        let effects = store.send(.start)
        XCTAssertEqual(store.state.phase, .running)
        XCTAssertEqual(
            effects,
            [.endGoalEditing(restoreTargetFocus: true), .resizePanel(.l0)]
        )

        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("tests")
            .appendingPathComponent("store")
            .appendingPathComponent("goldens")
            .appendingPathComponent(ReplayFeedAdapter.fixtureFileName)
        let data = try Data(contentsOf: url)
        let fixture = try store.loadReplayFixture(data)
        XCTAssertEqual(fixture.run.runId, "run_golden")
        XCTAssertTrue(store.state.reviewingReplay)
        XCTAssertEqual(store.state.depth, .l2)
        XCTAssertEqual(store.state.selectedStepId, "step_golden")
    }
}
