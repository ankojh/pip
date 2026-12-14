import XCTest
import CoreGraphics
@testable import PipShell

final class AutoDodgeGeometryTests: XCTestCase {
    private let screen = CGRect(x: 0, y: 0, width: 1_440, height: 900)

    func testIntersectionRequiresPositiveArea() {
        let bar = CGRect(x: 100, y: 100, width: 200, height: 40)
        XCTAssertTrue(PipBarGeometry.intersects(CGRect(x: 150, y: 110, width: 10, height: 10), bar))
        XCTAssertFalse(PipBarGeometry.intersects(CGRect(x: 300, y: 100, width: 20, height: 40), bar))
        XCTAssertFalse(PipBarGeometry.intersects(CGRect(x: 100, y: 140, width: 200, height: 10), bar))
    }

    func testAutoDodgeFlipsEdgeWhenTargetIntersectsBar() {
        let current = PipBarGeometry.placement(edge: .bottom, screenVisibleFrame: screen)
        XCTAssertEqual(current.edge, .bottom)
        XCTAssertEqual(current.frame.origin.y, 12, accuracy: 0.001)
        XCTAssertEqual(current.frame.width, PipBarGeometry.defaultBarSize.width, accuracy: 0.001)

        let target = CGRect(x: 500, y: 0, width: 200, height: 100)
        XCTAssertTrue(PipBarGeometry.intersects(target, current.frame))

        let decision = PipBarGeometry.dodge(
            targetFrame: target,
            currentPlacement: current,
            screenVisibleFrame: screen
        )
        XCTAssertTrue(decision.didDodge)
        XCTAssertFalse(decision.bestEffort)
        XCTAssertEqual(decision.placement.edge, .top)
        XCTAssertFalse(PipBarGeometry.intersects(target, decision.placement.frame))
        XCTAssertEqual(
            decision.placement.frame.maxY,
            screen.maxY - PipBarGeometry.defaultMargin,
            accuracy: 0.001
        )
    }

    func testBarStaysPutWhenTheTargetIsElsewhere() {
        let current = PipBarGeometry.placement(edge: .bottom, screenVisibleFrame: screen)
        let target = CGRect(x: 120, y: 420, width: 180, height: 60)
        let decision = PipBarGeometry.dodge(
            targetFrame: target,
            currentPlacement: current,
            screenVisibleFrame: screen
        )
        XCTAssertFalse(decision.didDodge)
        XCTAssertFalse(decision.bestEffort)
        XCTAssertEqual(decision.placement, current)
        XCTAssertTrue(decision.reason.contains("does not intersect"))
    }

    func testFullScreenTargetIsReportedAsBestEffortNotAsACleanDodge() {
        let current = PipBarGeometry.placement(edge: .bottom, screenVisibleFrame: screen)
        let target = screen
        let decision = PipBarGeometry.dodge(
            targetFrame: target,
            currentPlacement: current,
            screenVisibleFrame: screen
        )
        XCTAssertTrue(decision.didDodge)
        XCTAssertTrue(decision.bestEffort)
        XCTAssertEqual(decision.placement.edge, .top)
        XCTAssertTrue(decision.reason.contains("best-effort"))
    }

    func testPlacementIsClampedToTheVisibleFrameOnNarrowScreens() {
        let narrow = CGRect(x: 40, y: 20, width: 300, height: 600)
        let placement = PipBarGeometry.placement(
            edge: .bottom,
            screenVisibleFrame: narrow
        )
        XCTAssertGreaterThanOrEqual(placement.frame.minX, narrow.minX + 12)
        XCTAssertLessThanOrEqual(placement.frame.maxX, narrow.maxX - 12)
        XCTAssertGreaterThanOrEqual(placement.frame.minY, narrow.minY + 12)
        XCTAssertLessThanOrEqual(placement.frame.width, PipBarGeometry.maximumBarWidth)
    }

    func testTopCenterPreferencePlacesTheBarAtTheTopEdge() {
        let placement = PipBarGeometry.placement(edge: .top, screenVisibleFrame: screen)
        XCTAssertEqual(placement.edge, .top)
        XCTAssertEqual(
            placement.frame.midX,
            screen.midX,
            accuracy: 0.001
        )
        XCTAssertEqual(
            placement.frame.maxY,
            screen.maxY - PipBarGeometry.defaultMargin,
            accuracy: 0.001
        )
    }

    func testDeeperContentPlacementIsNotLimitedToTheBarWidth() {
        let placement = PipBarGeometry.contentPlacement(
            edge: .bottom,
            screenVisibleFrame: screen,
            contentSize: CGSize(width: 700, height: 600)
        )
        XCTAssertEqual(placement.frame.width, 700, accuracy: 0.001)
        XCTAssertEqual(placement.frame.height, 600, accuracy: 0.001)
        XCTAssertEqual(placement.frame.midX, screen.midX, accuracy: 0.001)
    }

    func testPersistedHorizontalOffsetMovesTheBarAwayFromCenter() {
        let placement = PipBarGeometry.contentPlacement(
            edge: .bottom,
            screenVisibleFrame: screen,
            contentSize: PipBarGeometry.defaultBarSize,
            horizontalOffset: 120
        )
        XCTAssertEqual(placement.frame.midX, screen.midX + 120, accuracy: 0.001)
    }

    func testEdgeMemoryPersistsEdgeAndOffsetAndResetsToBottomCenter() {
        let store = PipInMemoryKeyValueStore()
        let memory = PipBarEdgeMemory(store: store)
        XCTAssertEqual(memory.preferredEdge, .bottom)
        XCTAssertEqual(memory.horizontalOffset, 0, accuracy: 0.001)

        memory.remember(edge: .top, horizontalOffset: 120)
        let reloaded = PipBarEdgeMemory(store: store)
        XCTAssertEqual(reloaded.preferredEdge, .top)
        XCTAssertEqual(reloaded.horizontalOffset, 120, accuracy: 0.001)

        reloaded.setPreferredEdge(.bottom)
        XCTAssertEqual(PipBarEdgeMemory(store: store).preferredEdge, .bottom)

        reloaded.reset()
        let reset = PipBarEdgeMemory(store: store)
        XCTAssertEqual(reset.preferredEdge, .bottom)
        XCTAssertEqual(reset.horizontalOffset, 0, accuracy: 0.001)
    }
}
