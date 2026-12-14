// Mode isolation: predict, observe and L4 must never obtain an actuator handle.

import XCTest
import PipSchema
@testable import PipShell

final class ExecutionModeGuardTests: XCTestCase {
    func testPredictAndL4NeverReceiveAnActuatorHandle() {
        let guardRail = ExecutionModeGuard(clock: { 1_000 })
        guardRail.bindSession(sessionId: "ses", generation: 1)
        for mode in [ActuatorExecutionMode.predict, .l4, .observe] {
            guardRail.setMode(mode)
            XCTAssertNil(
                guardRail.issueHandle(for: mode, sessionId: "ses", generation: 1),
                "\(mode.rawValue) must not be able to hold an actuator handle"
            )
        }
    }

    func testStepAndBoundedAutonomyReceiveAHandle() throws {
        let guardRail = ExecutionModeGuard(clock: { 1_000 })
        guardRail.bindSession(sessionId: "ses", generation: 2)
        for mode in [ActuatorExecutionMode.step, .boundedAutonomy] {
            guardRail.setMode(mode)
            let handle = try XCTUnwrap(
                guardRail.issueHandle(for: mode, sessionId: "ses", generation: 2)
            )
            XCTAssertTrue(guardRail.validate(handle, sessionId: "ses", generation: 2))
        }
    }

    func testSwitchingToAPredictOrL4ModeRevokesEveryLiveHandle() throws {
        let guardRail = ExecutionModeGuard(clock: { 1_000 })
        guardRail.bindSession(sessionId: "ses", generation: 1)
        guardRail.setMode(.step)
        let handle = try XCTUnwrap(guardRail.issueHandle(for: .step, sessionId: "ses", generation: 1))
        guardRail.setMode(.l4)
        XCTAssertFalse(guardRail.validate(handle, sessionId: "ses", generation: 1))
        XCTAssertNil(guardRail.issueHandle(for: .l4, sessionId: "ses", generation: 1))
    }

    func testAHandleFromAnotherSessionOrGenerationIsRejected() throws {
        let guardRail = ExecutionModeGuard(clock: { 1_000 })
        guardRail.bindSession(sessionId: "ses_a", generation: 1)
        guardRail.setMode(.step)
        let handle = try XCTUnwrap(
            guardRail.issueHandle(for: .step, sessionId: "ses_a", generation: 1)
        )
        XCTAssertFalse(guardRail.validate(handle, sessionId: "ses_b", generation: 1))
        XCTAssertFalse(guardRail.validate(handle, sessionId: "ses_a", generation: 99))
    }

    func testAHandleIssuedByOneGuardIsNotAcceptedByAnother() throws {
        let first = ExecutionModeGuard(clock: { 1_000 })
        first.bindSession(sessionId: "ses", generation: 1)
        first.setMode(.step)
        let handle = try XCTUnwrap(first.issueHandle(for: .step, sessionId: "ses", generation: 1))

        let second = ExecutionModeGuard(clock: { 1_000 })
        second.bindSession(sessionId: "ses", generation: 1)
        second.setMode(.step)
        XCTAssertFalse(second.validate(handle, sessionId: "ses", generation: 1))
    }
}
