import XCTest
import PipShell

final class L0ElementAuditTests: XCTestCase {
    func testIdleRendersAtMostThreeInteractiveElements() {
        let audit = L0ElementAudit.audit(.idle)
        XCTAssertLessThanOrEqual(audit.visibleCount, L0ElementAudit.idleElementBudget)
        XCTAssertEqual(audit.visibleCount, 3)
        XCTAssertEqual(
            audit.visibleElements,
            [.goalField, .profilePill, .startButton]
        )
        XCTAssertTrue(audit.isCompliant, "\(audit.violations)")
    }

    func testRunningRendersAtMostFourInteractiveElements() {
        let audit = L0ElementAudit.audit(.running)
        XCTAssertLessThanOrEqual(audit.visibleCount, L0ElementAudit.runningElementBudget)
        XCTAssertEqual(audit.visibleCount, 4)
        XCTAssertEqual(
            audit.visibleElements,
            [.statusStepChip, .pauseButton, .stopButton, .takeOverButton]
        )
        XCTAssertTrue(audit.visibleElements.contains(.stopButton))
        XCTAssertTrue(audit.isCompliant, "\(audit.violations)")
    }

    func testEveryDeclaredPhaseStaysWithinItsBudgetAndHasStopWhenActive() {
        for phase in PipRunPhase.allCases {
            let audit = L0ElementAudit.audit(phase)
            XCTAssertTrue(audit.isCompliant, "\(phase): \(audit.violations)")
            if phase == .running {
                XCTAssertTrue(
                    audit.visibleElements.contains(.stopButton),
                    "Running must keep Stop reachable"
                )
            }
        }
        XCTAssertTrue(L0ElementAudit.violationsAcrossAllPhases().isEmpty)
    }

    func testPausedOffersStepResumeTakeOverAndInspect() {
        let audit = L0ElementAudit.audit(.paused)
        XCTAssertEqual(audit.visibleCount, 4)
        XCTAssertEqual(
            audit.visibleElements,
            [.stepButton, .resumeButton, .takeOverButton, .inspectButton]
        )
    }

    func testApprovalPromptIsInlineButNeverADeepSurface() {
        let audit = L0ElementAudit.audit(.approvalRequired)
        XCTAssertEqual(audit.visibleCount, 3)
        XCTAssertTrue(audit.visibleElements.contains(.allowOnceButton))
        XCTAssertTrue(audit.visibleElements.contains(.denyButton))
        XCTAssertEqual(audit.visibleElements, [.allowOnceButton, .denyButton, .expandDetailButton])
    }

    func testAccessibilityNodesAreLabelledAndFocusable() {
        for phase in PipRunPhase.allCases {
            let nodes = L0ElementAudit.accessibilityNodes(for: phase)
            XCTAssertFalse(nodes.isEmpty)
            for node in nodes {
                XCTAssertFalse(node.label.isEmpty, "\(node.element) has no label")
                XCTAssertFalse(node.hint?.isEmpty ?? false, "\(node.element) has an empty hint")
                XCTAssertTrue(node.isFocusable, "\(node.element) must be focusable")
                XCTAssertFalse(node.role.isEmpty)
            }
        }
    }

    func testNoForbiddenSurfaceAppearsAmongL0Elements() {
        let forbidden = Set(L0ForbiddenSurface.allCases.map(\.rawValue))
        for phase in PipRunPhase.allCases {
            for element in L0ElementAudit.elements(for: phase) {
                XCTAssertFalse(
                    forbidden.contains(element.rawValue),
                    "\(element) is a forbidden L0 surface"
                )
            }
        }
        XCTAssertEqual(L0ForbiddenSurface.allCases.count, 7)
    }

    func testBudgetsAreExplicitConstantsNotRenderEstimates() {
        XCTAssertEqual(L0ElementAudit.idleElementBudget, 3)
        XCTAssertEqual(L0ElementAudit.runningElementBudget, 4)
        XCTAssertEqual(L0ElementAudit.pausedElementBudget, 4)
        XCTAssertEqual(L0ElementAudit.approvalRequiredElementBudget, 3)
        XCTAssertEqual(L0ElementAudit.terminalElementBudget, 2)
        XCTAssertEqual(L0ElementAudit.budget(for: .idle), 3)
        XCTAssertEqual(L0ElementAudit.budget(for: .running), 4)
    }
}
