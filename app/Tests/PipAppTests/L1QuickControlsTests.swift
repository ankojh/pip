import XCTest
@testable import PipShell

final class L1QuickControlsTests: XCTestCase {
    private func model(
        disabledReasons: [L1QuickRow: String] = [:]
    ) -> L1QuickControlsModel {
        L1QuickControlsModel(
            profileName: "Default",
            modelName: "qwen2-vl-2b",
            mode: .observe,
            perception: .pixelsOnly,
            reasoningEffort: .medium,
            actionBudget: 20,
            disabledReasons: disabledReasons
        )
    }

    func testQuickControlsHaveFiveRowsAndTwoQuietLinks() {
        XCTAssertEqual(L1QuickRow.allCases.count, 5)
        XCTAssertEqual(L1QuickControlsModel.rows.count, 5)
        XCTAssertEqual(
            L1QuickControlsModel.rows.map(\.label),
            ["Profile", "Mode", "Perception", "Reasoning Effort", "Action Budget"]
        )
        XCTAssertEqual(L1QuickControlsModel.definitions.count, 5)
        XCTAssertEqual(L1DeepLink.allCases.count, 2)
        XCTAssertEqual(
            L1QuickControlsModel.quietLinks,
            [.timelineL2, .sideToolsL4]
        )
        XCTAssertEqual(L1QuickControlsModel.maximumRows, 5)
        XCTAssertEqual(L1QuickControlsModel.maximumQuietLinks, 2)
    }

    func testRecordingDepthIsNotASixthRow() {
        let rowNames = L1QuickRow.allCases.map(\.rawValue)
        XCTAssertFalse(rowNames.contains("recording_depth"))
        XCTAssertFalse(rowNames.contains(where: { $0.contains("recording") }))
    }

    func testSideToolsExplainsWhyItCannotOpenYet() {
        switch model().open(.sideToolsL4) {
        case .unavailable(let surface, let reason):
            XCTAssertEqual(surface, "Side Tools (L4)")
            XCTAssertTrue(reason.contains("M5"))
            XCTAssertEqual(reason, PipKeyboardLadder.sideToolsUnavailableReason)
        case .open(let depth):
            XCTFail("Side Tools must not open an empty L4 workbench, got \(depth)")
        }
    }

    func testTimelineLinkOpensTheL2Drawer() {
        XCTAssertEqual(model().open(.timelineL2), .open(.l2))
    }

    func testUnsupportedControlsStayVisibleButDisabledWithAReason() {
        let reason = "The active backend does not expose logprobs."
        let availability = model(disabledReasons: [.reasoningEffort: reason])
            .availability(for: .reasoningEffort)
        guard case .disabled(let shown) = availability else {
            return XCTFail("expected a disabled row")
        }
        XCTAssertEqual(shown, reason)
        XCTAssertFalse(availability.isEnabled)
    }

    func testEveryRowHasAnAvailabilitySummary() {
        let model = model()
        for row in L1QuickRow.allCases {
            let availability = model.availability(for: row)
            XCTAssertTrue(availability.isEnabled)
            XCTAssertFalse(availability.summary.isEmpty)
        }
        XCTAssertTrue(model.availability(for: .profile).summary.contains("qwen2-vl-2b"))
    }

    func testHybridPerceptionIsExplicitlyDisabledUntilM4() {
        let reasons = model().disabledPerceptionModes
        XCTAssertNil(reasons[.pixelsOnly])
        let hybrid = reasons[.hybrid]
        XCTAssertNotNil(hybrid)
        XCTAssertTrue(hybrid?.contains("M4") ?? false)
    }

    func testUnavailableExecutionModesCarryTheirMilestones() {
        XCTAssertNil(PipExecutionMode.observe.unavailableReason)
        XCTAssertTrue(PipExecutionMode.step.unavailableReason?.contains("M2") ?? false)
        XCTAssertTrue(PipExecutionMode.auto.unavailableReason?.contains("M3") ?? false)
        XCTAssertEqual(PipExecutionMode(rawValue: "observe"), .observe)
    }

    func testReasoningOffIsDisabledWithItsRealMapping() {
        XCTAssertNil(PipReasoningEffort.low.unavailableReason)
        XCTAssertNil(PipReasoningEffort.medium.unavailableReason)
        XCTAssertNil(PipReasoningEffort.high.unavailableReason)
        XCTAssertTrue(PipReasoningEffort.off.unavailableReason?.contains("M1") ?? false)
    }
}
