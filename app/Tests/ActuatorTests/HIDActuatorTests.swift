// Full native action surface through the single-owner actuator: clicks, hover,
// drag, scroll, Unicode text/paste, shortcuts, scoped focus, privacy and unresolved
// acknowledgements.

import XCTest
import PipSchema
@testable import PipShell

final class HIDActuatorTests: XCTestCase {
    func testClickDoubleClickRightClickAndHoverPostBoundedSequences() throws {
        let harness = ActuatorHarness()
        let click = try harness.dispatch(
            harness.makeIntent(
                actionType: .click,
                target: ActuatorHarness.desktopPointTarget(),
                dispatchId: "dsp_click"
            )
        )
        XCTAssertEqual(click.status, .posted)
        XCTAssertEqual(harness.sink.classes, ["move", "mouse_down_left_1", "mouse_up_left_1"])

        let second = ActuatorHarness()
        _ = try second.dispatch(
            second.makeIntent(
                actionType: .doubleClick,
                target: ActuatorHarness.desktopPointTarget(),
                dispatchId: "dsp_double"
            )
        )
        XCTAssertEqual(
            second.sink.classes,
            [
                "move",
                "mouse_down_left_1", "mouse_up_left_1",
                "mouse_down_left_2", "mouse_up_left_2"
            ]
        )

        let third = ActuatorHarness()
        _ = try third.dispatch(
            third.makeIntent(
                actionType: .rightClick,
                target: ActuatorHarness.desktopPointTarget(),
                dispatchId: "dsp_right"
            )
        )
        XCTAssertEqual(
            third.sink.classes,
            ["move", "mouse_down_right_1", "mouse_up_right_1"]
        )

        let fourth = ActuatorHarness()
        _ = try fourth.dispatch(
            fourth.makeIntent(
                actionType: .move,
                target: ActuatorHarness.desktopPointTarget(),
                dispatchId: "dsp_hover"
            )
        )
        XCTAssertEqual(fourth.sink.classes, ["move"])
    }

    func testMiddleClickPartialPostThrowsPostOutcomeUnknownWithoutRetry() throws {
        let harness = ActuatorHarness()
        let handle = try XCTUnwrap(harness.issueHandle())
        harness.sink.failOnEvent = 2

        XCTAssertThrowsError(
            try harness.actuator.middleClick(
                at: DesktopLocation(x: 300, y: 200),
                dispatchId: "dsp_middle_partial",
                handle: handle,
                runtime: harness.runtime
            )
        ) { error in
            guard let actuatorError = error as? HIDActuatorError,
                  case .postOutcomeUnknown = actuatorError else {
                return XCTFail("expected a post-outcome-unknown error, got \(error)")
            }
        }
        XCTAssertEqual(harness.sink.postedEventCount, 1)
        XCTAssertEqual(harness.audit.snapshot.last?.status, "unresolved")
        XCTAssertTrue(
            (harness.audit.snapshot.last?.detail ?? "").contains("never retried automatically")
        )
        XCTAssertFalse(harness.tracker.hasHeldPipInput)
    }

    func testMiddleClickAndScopedFocusAreNativeGestures() throws {
        let harness = ActuatorHarness()
        let handle = try XCTUnwrap(harness.issueHandle())
        let middle = try harness.actuator.middleClick(
            at: DesktopLocation(x: 300, y: 200),
            dispatchId: "dsp_middle",
            handle: handle,
            runtime: harness.runtime
        )
        XCTAssertEqual(middle.status, .posted)
        XCTAssertEqual(
            harness.sink.classes,
            ["move", "mouse_down_middle_1", "mouse_up_middle_1"]
        )

        let focus = try harness.actuator.raiseApp(
            appBundleId: "com.example.invented",
            dispatchId: "dsp_raise",
            handle: handle,
            runtime: harness.runtime
        )
        XCTAssertEqual(focus.status, .posted)
        XCTAssertEqual(harness.sink.classes.last, "raise_app")
        XCTAssertEqual(harness.focusExpectations.last?.bundleIdentifier, "com.example.invented")
    }

    func testBoundedDragPostsIntermediateMovesAndReleases() throws {
        let harness = ActuatorHarness()
        harness.dragResolver.plan = DragPlan(
            start: DesktopLocation(x: 420, y: 318),
            end: DesktopLocation(x: 620, y: 418)
        )
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .drag,
                target: ActuatorHarness.desktopPointTarget(),
                dispatchId: "dsp_drag"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(harness.sink.classes.first, "move")
        XCTAssertEqual(harness.sink.classes.filter { $0 == "move" }.count, 9)
        XCTAssertEqual(harness.sink.classes.last, "mouse_up_left_1")
        XCTAssertFalse(harness.tracker.hasHeldPipInput)
    }

    func testStopMidDragSuppressesRemainingMovesAndReleasesTheButton() throws {
        let harness = ActuatorHarness()
        harness.dragResolver.plan = DragPlan(
            start: DesktopLocation(x: 420, y: 318),
            end: DesktopLocation(x: 620, y: 418)
        )
        harness.sink.onEvent = { count in
            if count == 3 {
                harness.safety.inhibit(reason: .physicalMouse, detectedAtMS: harness.clock.nowMS)
            }
        }
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .drag,
                target: ActuatorHarness.desktopPointTarget(),
                dispatchId: "dsp_drag_stop"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("cleanup release"))
        XCTAssertEqual(harness.sink.postedEventCount, 3)
        XCTAssertEqual(harness.releasePoster.buttons, [.left])
        XCTAssertFalse(harness.tracker.hasHeldPipInput)
    }

    func testScrollPostsABoundedScrollEvent() throws {
        let harness = ActuatorHarness()
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .scroll,
                target: ActuatorHarness.desktopPointTarget(),
                payload: ActuatorHarness.scrollPayload(dy: -120),
                dispatchId: "dsp_scroll"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(harness.sink.classes, ["scroll"])
    }

    func testUnicodeTypingNeverRetainsTheTypedText() throws {
        let harness = ActuatorHarness()
        let secret = "invented-notes-42-Ünïcode"
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .typeText,
                payload: ActuatorHarness.textPayload(secret),
                dispatchId: "dsp_unicode"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(harness.sink.textUnits.reduce(0, +), secret.utf16.count)
        XCTAssertFalse(harness.audit.exportJSON().contains(secret))
        XCTAssertFalse(harness.safety.healthLog.exportLines().joined().contains(secret))
        XCTAssertFalse(harness.sink.classes.contains(secret))
    }

    func testLargeOrMultilineTextUsesPasteAndRestoresTheClipboard() throws {
        let harness = ActuatorHarness()
        let text = "invented line one\ninvented line two"
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .typeText,
                payload: ActuatorHarness.textPayload(text),
                dispatchId: "dsp_paste"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(harness.sink.classes, ["paste_shortcut"])
        harness.clipboard.cancelAndRestoreNow()
        XCTAssertEqual(harness.pasteboard.currentText, "invented prior clipboard content")
        XCTAssertEqual(harness.clipboard.restoreOutcome, .restored)
    }

    func testSecureFieldRefusesTypingBeforeAnyEvent() throws {
        let harness = ActuatorHarness()
        harness.secureProbe.state = .secure
        let secret = "invented-password-should-never-post"
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .typeText,
                payload: ActuatorHarness.textPayload(secret),
                dispatchId: "dsp_secure"
            )
        )
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertTrue((ack.detail.resolved ?? "").contains("secure"))
        XCTAssertEqual(harness.sink.postedEventCount, 0)
        XCTAssertFalse(harness.audit.exportJSON().contains(secret))
    }

    func testShortcutIsBalancedAndLeavesNoHeldModifiers() throws {
        let harness = ActuatorHarness()
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .hotkey,
                payload: ActuatorHarness.keysPayload(["cmd", "shift", "t"]),
                dispatchId: "dsp_hotkey"
            )
        )
        XCTAssertEqual(ack.status, .posted)
        XCTAssertEqual(
            harness.sink.classes,
            [
                "modifier_down_command",
                "modifier_down_shift",
                "key_down_command+shift",
                "key_up_command+shift",
                "modifier_up_shift",
                "modifier_up_command"
            ]
        )
        XCTAssertFalse(harness.tracker.hasHeldPipInput)
    }

    func testUnknownKeyChordIsRejectedWithoutPosting() throws {
        let harness = ActuatorHarness()
        let ack = try harness.dispatch(
            harness.makeIntent(
                actionType: .keyPress,
                payload: ActuatorHarness.keysPayload(["not-a-key"]),
                dispatchId: "dsp_bad_key"
            )
        )
        XCTAssertEqual(ack.status, .rejected)
        XCTAssertEqual(harness.sink.postedEventCount, 0)
        XCTAssertFalse(harness.audit.exportJSON().contains("not-a-key"))
    }

    func testWaitFinishAndAbortNeverReachTheHidLayer() throws {
        for action in [ActionType.wait, .finish, .abort] {
            let harness = ActuatorHarness()
            let ack = try harness.dispatch(
                harness.makeIntent(
                    actionType: action,
                    dispatchId: "dsp_\(action.rawValue)"
                )
            )
            XCTAssertEqual(ack.status, .rejected)
            XCTAssertEqual(ack.preDispatchCheck, "not_run")
            XCTAssertEqual(harness.sink.postedEventCount, 0)
        }
    }

    func testLostAcknowledgementLeavesAnUnresolvedRecordAndIsNotRetried() throws {
        let harness = ActuatorHarness()
        let intent = try harness.makeIntent(
            actionType: .click,
            target: ActuatorHarness.desktopPointTarget(),
            dispatchId: "dsp_lost_ack"
        )
        harness.sink.failOnEvent = 2

        XCTAssertThrowsError(try harness.dispatch(intent)) { error in
            guard let actuatorError = error as? HIDActuatorError,
                  case .postOutcomeUnknown = actuatorError else {
                return XCTFail("expected a post-outcome-unknown error, got \(error)")
            }
        }
        XCTAssertEqual(harness.audit.snapshot.last?.status, "unresolved")

        let retry = try harness.dispatch(intent)
        XCTAssertEqual(retry.status, .rejected)
        XCTAssertTrue((retry.detail.resolved ?? "").contains("never replayed"))
    }

    func testConcurrentDispatchIsRefusedByTheSingleOwner() throws {
        let harness = ActuatorHarness()
        let outer = try harness.makeIntent(
            actionType: .click,
            target: ActuatorHarness.desktopPointTarget(),
            dispatchId: "dsp_outer"
        )
        let inner = try harness.makeIntent(
            actionType: .move,
            target: ActuatorHarness.desktopPointTarget(),
            dispatchId: "dsp_inner"
        )
        let innerHandle = try XCTUnwrap(harness.issueHandle())
        var innerAck: DispatchAck?
        harness.sink.onEvent = { _ in
            innerAck = try? harness.actuator.dispatch(
                inner,
                handle: innerHandle,
                runtime: harness.runtime
            )
        }
        let outerAck = try harness.dispatch(outer)
        XCTAssertEqual(outerAck.status, .posted)
        XCTAssertEqual(innerAck?.status, .rejected)
        XCTAssertTrue((innerAck?.detail.resolved ?? "").contains("single-owner"))
    }
}
