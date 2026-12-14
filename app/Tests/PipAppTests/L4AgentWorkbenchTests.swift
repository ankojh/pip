import XCTest
import PipSchema
import SwiftUI
@testable import PipShell

/// M5·1 acceptance tests for the isolated L4 shell and Agent Workbench.
///
/// These tests are pure value/registry checks: no window server, no screen
/// capture, no permission and no desktop input. `swift test` runs them on macOS;
/// the Linux CI host verifies the same invariants structurally in
/// `tests/workbenches/agent/test_swift_parity.py`.
final class L4AgentWorkbenchTests: XCTestCase {
    // MARK: Isolation

    func testIsolationBadgeIsPermanent() {
        XCTAssertEqual(L4Isolation.badge, "Isolated · Zero Live Desktop Input")
        XCTAssertEqual(L4Isolation.executionMode, "predict_only_isolated")
        XCTAssertEqual(L4Isolation.apiVersion, "m5.1.l4-shell.v1")

        var shell = L4WorkbenchShell()
        XCTAssertEqual(shell.isolationBadge, L4Isolation.badge)
        let ladder = PipKeyboardLadder(depth: .l2, selectedStepId: "step-0002", isPaused: true)
        _ = shell.open(tab: .agent, from: .keyboardShortcut, ladder: ladder)
        XCTAssertEqual(shell.state.isolationBadge, L4Isolation.badge)
        XCTAssertTrue(shell.state.statusLine.contains("Side Tools open"))
        XCTAssertEqual(L4WorkbenchRootView(registry: L4WorkbenchRegistry()).registry.registeredTabs, [.agent])
    }

    func testZeroLiveActuatorHandleRejectsDispatch() {
        XCTAssertFalse(L4Isolation.liveActuatorAvailable)
        XCTAssertTrue(L4Isolation.deniedCapabilities.contains("cg_event_post"))
        XCTAssertTrue(L4Isolation.deniedCapabilities.contains("hid_event_post"))
        L4DesktopDispatchGuard.assertNoLiveActuator()
        XCTAssertThrowsError(try L4DesktopDispatchGuard.reject("click")) { error in
            XCTAssertEqual(
                error as? L4DispatchError,
                L4DispatchError.actuationForbidden(action: "click")
            )
        }
    }

    func testOpeningAndClosingSideToolsLeavesL0ToL2Untouched() {
        var ladder = PipKeyboardLadder(
            depth: .l2,
            selectedStepId: "step-0004",
            isPaused: true
        )
        var shell = L4WorkbenchShell()
        let before = L4L0L2Snapshot(ladder: ladder)

        guard case let .opened(tab, source, preserved) = shell.open(
            tab: .agent,
            from: .keyboardShortcut,
            ladder: ladder
        ) else {
            return XCTFail("Command-Shift-L must open the Agent tab")
        }
        XCTAssertEqual(tab, .agent)
        XCTAssertEqual(source, .keyboardShortcut)
        XCTAssertEqual(preserved, before)
        XCTAssertEqual(ladder.depth, .l2)
        XCTAssertEqual(ladder.selectedStepId, "step-0004")
        XCTAssertTrue(ladder.isPaused)
        XCTAssertTrue(shell.assertL0L2Untouched(ladder))
        XCTAssertEqual(shell.state.openCount, 1)

        guard case let .closed(closedSnapshot) = shell.close(ladder: ladder) else {
            return XCTFail("Closing Side Tools must succeed")
        }
        XCTAssertEqual(closedSnapshot, before)
        XCTAssertFalse(shell.state.isOpen)
        XCTAssertEqual(shell.state.closeCount, 1)
        XCTAssertEqual(ladder.depth, .l2)
        XCTAssertEqual(ladder.selectedStepId, "step-0004")
        XCTAssertTrue(ladder.isPaused)
    }

    func testSideToolsShellRefusesToClaimACleanCloseWhenL0ToL2Moved() {
        var ladder = PipKeyboardLadder(
            depth: .l2,
            selectedStepId: "step-0004",
            isPaused: true
        )
        var shell = L4WorkbenchShell()
        _ = shell.open(tab: .agent, from: .quickControls, ladder: ladder)
        ladder.preserveContext(selectedStepId: "step-0005", isPaused: false)
        guard case .refused = shell.close(ladder: ladder) else {
            return XCTFail("A changed L0-L2 state must refuse a clean close")
        }
        XCTAssertTrue(shell.state.isOpen)
        XCTAssertFalse(shell.assertL0L2Untouched(ladder))
    }

    func testSideToolsShortcutNeverChangesOperatorDepth() {
        var ladder = PipKeyboardLadder(depth: .l2, selectedStepId: "step-0004", isPaused: true)
        var shell = L4WorkbenchShell()
        let route = L4ShortcutRouter.route(.openSideTools, ladder: &ladder, shell: &shell)
        guard case .handledBySideTools(.opened(let tab, let source, _)) = route else {
            return XCTFail("Command-Shift-L must be handled by the L4 shell")
        }
        XCTAssertEqual(tab, .agent)
        XCTAssertEqual(source, .keyboardShortcut)
        XCTAssertEqual(ladder.depth, .l2)
        XCTAssertEqual(ladder.selectedStepId, "step-0004")
        XCTAssertTrue(ladder.isPaused)

        let delegated = L4ShortcutRouter.route(.openStageTuning, ladder: &ladder, shell: &shell)
        guard case .delegatedToLadder(.depthChanged(let from, let to, _)) = delegated else {
            return XCTFail("Every other shortcut stays on the L0-L3 ladder")
        }
        XCTAssertEqual(from, .l2)
        XCTAssertEqual(to, .l3)
    }

    func testShellNeverAutoOpensDuringComputerUse() {
        XCTAssertFalse(L4WorkbenchShell.autoOpensDuringComputerUse)
        XCTAssertFalse(L4WorkbenchShell().state.isOpen)
        XCTAssertEqual(L4WorkbenchShell.shortcutDescription, "⌘⇧L")
        XCTAssertTrue(L4WorkbenchShell.windowTitle.contains("Side Tools"))
        // An idempotent second open selects the tab instead of opening a second window.
        let ladder = PipKeyboardLadder()
        var shell = L4WorkbenchShell()
        _ = shell.open(tab: .agent, from: .keyboardShortcut, ladder: ladder)
        guard case .selected(let tab) = shell.open(tab: .reasoning, from: .programmatic, ladder: ladder)
        else {
            return XCTFail("A second open must select the requested tab")
        }
        XCTAssertEqual(tab, .reasoning)
        XCTAssertEqual(shell.state.openCount, 1)
    }

    // MARK: Registries

    func testTabRegistryShowsHonestUnavailableUntilRegistered() throws {
        let registry = L4WorkbenchRegistry()
        XCTAssertTrue(registry.isRegistered(.agent))
        XCTAssertEqual(registry.registeredTabs, [.agent])
        XCTAssertEqual(L4WorkbenchRegistry.frozenAPIVersion, "m5.1.l4-tabs.v1")

        for tab in [L4WorkbenchTab.llm, .reasoning, .rsi, .compare] {
            guard case .unavailable(let notice) = registry.resolve(tab) else {
                return XCTFail("\(tab) must be unavailable before registration")
            }
            XCTAssertEqual(notice.owningTicket, tab.owningTicket)
            XCTAssertTrue(notice.message.contains("Nothing is rendered until its owning ticket registers a view"))
            XCTAssertFalse(registry.isRegistered(tab))
        }

        try registry.register(.reasoning) { AnyView(Text("Reasoning placeholder")) }
        XCTAssertTrue(registry.isRegistered(.reasoning))
        guard case .registered = registry.resolve(.reasoning) else {
            return XCTFail("A registered tab must resolve to its view")
        }
        XCTAssertThrowsError(try registry.register(.reasoning) { AnyView(EmptyView()) }) { error in
            XCTAssertEqual(
                error as? L4TabRegistrationError,
                L4TabRegistrationError.alreadyRegistered(.reasoning)
            )
        }
        registry.freeze()
        XCTAssertThrowsError(try registry.register(.rsi) { AnyView(EmptyView()) }) { error in
            XCTAssertEqual(error as? L4TabRegistrationError, L4TabRegistrationError.registryFrozen)
        }
    }

    func testAgentMemorySlotFallsBackUntilM52Registers() throws {
        let registry = L4AgentSubviewRegistry()
        XCTAssertEqual(
            registry.registeredSubviews,
            [.stepGraph, .groundingLab, .schemaEditor, .contextPatch]
        )
        guard case .unavailable(let notice) = registry.resolve(.memory) else {
            return XCTFail("The memory seat must be unavailable until M5·2 registers")
        }
        XCTAssertEqual(notice.owningTicket, "M5·2")
        XCTAssertTrue(notice.message.contains("M5·2 registers MemoryView"))
        XCTAssertTrue(notice.message.contains("no placeholder memory data"))
        XCTAssertFalse(registry.isRegistered(.memory))

        try registry.register(.memory) { AnyView(Text("MemoryView placeholder")) }
        XCTAssertTrue(registry.isRegistered(.memory))
        guard case .registered = registry.resolve(.memory) else {
            return XCTFail("M5·2 registration must make the memory seat available")
        }
        XCTAssertThrowsError(try registry.register(.memory) { AnyView(EmptyView()) }) { error in
            XCTAssertEqual(
                error as? L4AgentSubviewRegistrationError,
                .alreadyRegistered(.memory)
            )
        }
    }

    // MARK: Step graph and hooks

    func testStepGraphCoversAllEightStagesAndGuardedStages() {
        XCTAssertEqual(
            L4StepGraphModel.stageOrder.map(\.rawValue),
            [
                "on_observe",
                "on_context",
                "on_prompt",
                "on_reason",
                "on_propose",
                "on_review",
                "on_verify",
                "on_memory",
            ]
        )
        XCTAssertEqual(L4StepGraphModel.stageOrder.count, 8)
        XCTAssertTrue(L4HookStage.onReview.isGuarded)
        XCTAssertTrue(L4HookStage.onVerify.isGuarded)
        XCTAssertFalse(L4HookStage.onContext.isGuarded)
        XCTAssertTrue(L4StepGraphModel.isolatedForkNote.contains("isolated predict-only fork"))
        XCTAssertTrue(L4StepGraphModel.mutationAuthorityNote.contains("immutable policy gate"))
    }

    func testHookAttachmentAndRecordedDiff() {
        var model = L4StepGraphModel()
        _ = model.attach(stage: .onContext, mode: .readOnlyTap)
        _ = model.attach(stage: .onReview, mode: .mutatingMiddleware)
        XCTAssertEqual(model.attachments(for: .onContext).count, 1)
        XCTAssertEqual(model.attachments(for: .onContext).first?.mode, .readOnlyTap)
        XCTAssertTrue(model.hasGuardedMutation)

        let before = String(repeating: "a", count: 64)
        let after = String(repeating: "b", count: 64)
        model.record(
            L4HookDiffRecord(
                id: "invocation-1",
                stage: .onContext,
                hookId: "workbench.context.drop",
                mode: .mutatingMiddleware,
                outcome: .applied,
                beforeHash: before,
                afterHash: after,
                mutated: true,
                mutationBytes: 128,
                diffPaths: ["$.blocks[5].included"],
                changeCount: 1,
                authorityNote: "isolated fork"
            )
        )
        XCTAssertEqual(model.records(for: .onContext).count, 1)
        let record = model.records(for: .onContext)[0]
        XCTAssertTrue(record.mutated)
        XCTAssertEqual(record.beforeHashPrefix, String(repeating: "a", count: 12) + "…")
        XCTAssertTrue(record.afterHashPrefix.hasPrefix(String(repeating: "b", count: 12)))

        let attachmentID = model.attachments(for: .onContext)[0].id
        model.detach(id: attachmentID)
        XCTAssertTrue(model.attachments(for: .onContext).isEmpty)
    }

    // MARK: Grounding lab

    func testGroundingLabChannelsOverlayAndComparison() {
        var model = L4GroundingLabModel()
        XCTAssertEqual(model.enabledChannels, Set([L4PerceptionChannel.pixels]))
        XCTAssertFalse(model.toggle(.pixels))
        XCTAssertTrue(model.toggle(.ocr))
        XCTAssertEqual(model.channelSummary, "Pixels + OCR boxes")
        XCTAssertTrue(model.toggle(.setOfMark))
        XCTAssertTrue(model.enabledChannels.contains(.setOfMark))
        XCTAssertTrue(L4GroundingLabModel.overlayNote.contains("isolated copy"))

        model.setComparisonRows([
            L4GrounderComparisonRow(
                id: "grounder.a",
                label: "Pixel baseline",
                status: .succeeded,
                pointX: 90,
                pointY: 50,
                latencyMS: 10,
                errorPT: 0.5,
                withinTolerance: true
            ),
            L4GrounderComparisonRow(
                id: "grounder.b",
                label: "Broken backend",
                status: .failed,
                pointX: nil,
                pointY: nil,
                latencyMS: 3,
                errorPT: nil,
                withinTolerance: nil,
                failureDetail: "invented backend failure"
            ),
        ])
        XCTAssertTrue(model.hasFailure)
        XCTAssertEqual(model.successfulRows.count, 1)
        XCTAssertEqual(model.successfulRows.first?.pointLabel, "(90.0, 50.0) pt")
        XCTAssertEqual(model.comparisonRows.last?.failureDetail, "invented backend failure")
    }

    func testGroundingLabRetinaCoordinatesAndOverlayCount() {
        var model = L4GroundingLabModel()
        model.setRetinaDebug(
            rows: [
                L4RetinaCoordinateRow(space: "model_px", x: 120, y: 90),
                L4RetinaCoordinateRow(space: "capture_px", x: 160, y: 120),
                L4RetinaCoordinateRow(space: "desktop_pt", x: 80, y: 60),
            ],
            overlayMarkCount: 2
        )
        XCTAssertEqual(model.coordinateSpaces, ["model_px", "capture_px", "desktop_pt"])
        XCTAssertEqual(model.overlayMarkCount, 2)
        XCTAssertTrue(L4GroundingLabModel.transformNote.contains("desktop_pt"))
    }

    // MARK: Schema editor

    func testActionSchemaAlwaysRoutesThroughPolicy() {
        var model = L4ActionSchemaModel()
        XCTAssertEqual(model.definitions.count, ActionType.allCases.count)
        XCTAssertTrue(model.definitions.allSatisfy { $0.routedThroughPolicy })
        XCTAssertFalse(model.canAllowWithoutPolicyGate)
        XCTAssertTrue(L4ActionSchemaModel.policyGateNote.contains("immutable M2·1 policy gate"))

        let enabled = model.toggle(actionType: .click)
        XCTAssertFalse(enabled)
        XCTAssertEqual(model.disabledCount, 1)
        XCTAssertEqual(model.enabledCount, ActionType.allCases.count - 1)

        let tool = model.injectTool(actionType: .click, label: "Invented submit tool")
        XCTAssertTrue(tool.routedThroughPolicy)
        model.setToolEnabled(id: tool.id, enabled: false)
        XCTAssertFalse(model.tools.first?.isEnabled ?? true)
    }

    func testExperimentVerifierIsNeverAuthoritative() {
        var model = L4ActionSchemaModel()
        XCTAssertFalse(model.experimentVerifierCanBeAuthoritative)
        XCTAssertEqual(
            L4ActionSchemaModel.independentEvaluatorAuthority,
            "pip_eval.independent_evaluator"
        )
        XCTAssertTrue(
            L4ActionSchemaModel.verifierAuthorityNote.contains("never the independent evaluator")
        )
        guard let rule = model.addExperimentVerifierRule(label: "Invented experiment rule") else {
            return XCTFail("A valid experiment rule must be addable")
        }
        XCTAssertFalse(rule.isAuthoritative)
        XCTAssertEqual(rule.role, "experiment_component")
        XCTAssertEqual(model.verifierRules.count, 1)
        XCTAssertNil(model.addExperimentVerifierRule(label: "   "))
        XCTAssertFalse(model.experimentVerifierCanBeAuthoritative)
    }

    // MARK: Context patching and branches

    private func blocks() -> [L4ContextBlockView] {
        [
            L4ContextBlockView(
                id: "block-0001",
                sourceType: "system_prompt",
                tokenCount: 20,
                isLocked: true,
                order: 0
            ),
            L4ContextBlockView(
                id: "block-0006",
                sourceType: "screen_observation",
                tokenCount: 12,
                isLocked: false,
                order: 1
            ),
            L4ContextBlockView(
                id: "block-0007",
                sourceType: "memory",
                tokenCount: 8,
                isLocked: false,
                order: 2
            ),
        ]
    }

    func testLockedSafetyEnvelopeCannotBeDropped() {
        var model = L4ContextPatchModel(blocks: blocks(), parentStepId: "step-0003")
        XCTAssertTrue(model.safetyEnvelopeLocked)
        XCTAssertTrue(model.policyGateLocked)
        XCTAssertTrue(L4ContextPatchModel.lockedEnvelopeNote.contains("stay locked"))
        XCTAssertEqual(model.pinnedTokens, 20)
        XCTAssertEqual(model.observationTokens, 20)
        XCTAssertEqual(model.totalTokens, 40)

        XCTAssertFalse(model.drop("block-0001"))
        XCTAssertFalse(model.pin("block-0001"))
        XCTAssertFalse(model.move("block-0001", by: 1))
        XCTAssertTrue(model.drop("block-0006"))
        XCTAssertEqual(model.droppedBlockIds, ["block-0006"])
        XCTAssertEqual(model.observationTokens, 8)
        XCTAssertEqual(model.totalTokens, 28)
        XCTAssertTrue(model.pin("block-0007"))
        XCTAssertEqual(model.pinnedBlockIds.first, "block-0007")
    }

    func testIsolatedBranchKeepsBaselineImmutable() {
        var model = L4ContextPatchModel(blocks: blocks(), parentStepId: "step-0003")
        XCTAssertNil(model.forkBranch())
        XCTAssertTrue(model.drop("block-0006"))
        XCTAssertTrue(model.pin("block-0007"))
        model.patchAction(x: 200, y: 150)
        let baselineBlocks = model.blocks

        guard let branch = model.forkBranch(note: "invented target correction") else {
            return XCTFail("A patchable change must fork an isolated branch")
        }
        XCTAssertTrue(branch.baselineIntact)
        XCTAssertTrue(branch.isolated)
        XCTAssertEqual(branch.executionMode, "predict_only_isolated")
        XCTAssertTrue(branch.alignedBySubgoal)
        XCTAssertEqual(branch.parentStepId, "step-0003")
        XCTAssertTrue(branch.patchSummary.contains("dropped 1"))
        XCTAssertFalse(branch.baselineFingerprintPrefix.isEmpty)
        XCTAssertNotEqual(branch.baselineFingerprintPrefix, branch.branchFingerprintPrefix)
        XCTAssertEqual(model.branches.count, 1)
        XCTAssertEqual(model.blocks, baselineBlocks)
        XCTAssertTrue(L4ContextPatchModel.forkNote.contains("baseline is never mutated"))
    }

    func testSubgoalAlignedComparisonDoesNotPairStepNumbers() {
        let alignment = [
            L4SubgoalAlignment(
                subgoalId: "open",
                baselineStepIds: ["step-0001", "step-0002"],
                branchStepIds: ["branch-0001"],
                alignment: "matched"
            ),
            L4SubgoalAlignment(
                subgoalId: "submit",
                baselineStepIds: [],
                branchStepIds: ["branch-0002"],
                alignment: "branch_only"
            ),
        ]
        var model = L4ContextPatchModel(
            blocks: blocks(),
            parentStepId: "step-0003",
            subgoalAlignment: alignment
        )
        model.patchAction(x: 220, y: 210)
        guard let branch = model.forkBranch() else {
            return XCTFail("An action patch must fork a branch")
        }
        XCTAssertEqual(branch.subgoalAlignment.map(\.subgoalId), ["open", "submit"])
        XCTAssertEqual(branch.subgoalAlignment.first?.baselineStepIds ?? [], ["step-0001", "step-0002"])
        XCTAssertEqual(branch.subgoalAlignment.first?.branchStepIds, ["branch-0001"])
        XCTAssertEqual(branch.subgoalAlignment.last?.alignment, "branch_only")
        XCTAssertTrue(branch.alignedBySubgoal)
        XCTAssertTrue(L4ContextPatchModel.subgoalNote.contains("never by step number"))
    }
}
