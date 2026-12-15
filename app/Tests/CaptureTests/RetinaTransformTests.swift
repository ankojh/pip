import CoreGraphics
import XCTest
import PipSchema
@testable import PipShell

final class RetinaTransformTests: XCTestCase {
    func testCoordinateSpacesNameEveryOriginAndUnit() {
        XCTAssertEqual(
            Set(RetinaCoordinateSpace.allCases.map(\.rawValue)),
            [
                "model_px",
                "native_px",
                "window_local_pt",
                "cg_display_global_pt"
            ]
        )
        XCTAssertEqual(
            NativePixelRounding.maximumErrorPx,
            CGFloat(0.5),
            accuracy: 0
        )
    }

    func testMixedScaleMultiDisplayRoundTripsHaveZeroNativePixelError() throws {
        let fixture = try CaptureTestSupport.fixture()
        let displays = try XCTUnwrap(fixture["displays"] as? [[String: Any]])
        let cases = try XCTUnwrap(fixture["coordinate_cases"] as? [[String: Any]])
        var scales: Set<Double> = []

        for caseDictionary in cases {
            let transform = try CaptureTestSupport.transform(
                from: caseDictionary,
                displays: displays
            )
            scales.insert(Double(transform.backingScale))
            let hasWindow = caseDictionary["window"] is [String: Any]
            let points = try XCTUnwrap(caseDictionary["points"] as? [[String: Any]])
            for point in points {
                let model = CGPoint(
                    x: CGFloat(CaptureTestSupport.number(point["model_x"])),
                    y: CGFloat(CaptureTestSupport.number(point["model_y"]))
                )
                let native = CGPoint(
                    x: CGFloat(CaptureTestSupport.number(point["native_x"])),
                    y: CGFloat(CaptureTestSupport.number(point["native_y"]))
                )
                let global = CGPoint(
                    x: CGFloat(CaptureTestSupport.number(point["global_x"])),
                    y: CGFloat(CaptureTestSupport.number(point["global_y"]))
                )

                XCTAssertEqual(transform.modelToNative(model).x, native.x, accuracy: 0)
                XCTAssertEqual(transform.modelToNative(model).y, native.y, accuracy: 0)
                XCTAssertEqual(transform.nativeToModel(native).x, model.x, accuracy: 0)
                XCTAssertEqual(transform.nativeToModel(native).y, model.y, accuracy: 0)
                XCTAssertEqual(transform.nativeToGlobal(native).x, global.x, accuracy: 0)
                XCTAssertEqual(transform.nativeToGlobal(native).y, global.y, accuracy: 0)
                XCTAssertEqual(transform.globalToNative(global).x, native.x, accuracy: 0)
                XCTAssertEqual(transform.globalToNative(global).y, native.y, accuracy: 0)
                XCTAssertEqual(transform.modelToGlobal(model).x, global.x, accuracy: 0)
                XCTAssertEqual(transform.modelToGlobal(model).y, global.y, accuracy: 0)
                XCTAssertEqual(transform.globalToModel(global).x, model.x, accuracy: 0)
                XCTAssertEqual(transform.globalToModel(global).y, model.y, accuracy: 0)

                if hasWindow {
                    let local = CGPoint(
                        x: CGFloat(CaptureTestSupport.number(point["window_local_x"])),
                        y: CGFloat(CaptureTestSupport.number(point["window_local_y"]))
                    )
                    let localNative = try XCTUnwrap(transform.windowLocalToNative(local))
                    XCTAssertEqual(localNative.x, native.x, accuracy: 0)
                    XCTAssertEqual(localNative.y, native.y, accuracy: 0)
                    let back = try XCTUnwrap(transform.nativeToWindowLocal(native))
                    XCTAssertEqual(back.x, local.x, accuracy: 0)
                    XCTAssertEqual(back.y, local.y, accuracy: 0)
                    let localModel = try XCTUnwrap(transform.windowLocalToModel(local))
                    XCTAssertEqual(localModel.x, model.x, accuracy: 0)
                    XCTAssertEqual(localModel.y, model.y, accuracy: 0)
                } else {
                    XCTAssertNil(transform.windowLocalToNative(.zero))
                    XCTAssertNil(transform.nativeToWindowLocal(.zero))
                }
            }
        }

        XCTAssertEqual(scales, Set([1.0, 2.0]))
    }

    func testNegativeOriginExternalDisplaysLeftAndAbove() throws {
        let fixture = try CaptureTestSupport.fixture()
        let displays = try XCTUnwrap(fixture["displays"] as? [[String: Any]])
        let cases = try XCTUnwrap(fixture["coordinate_cases"] as? [[String: Any]])
        let negativeDisplayIds = Set(
            displays
                .filter {
                    CaptureTestSupport.number($0["origin_x"]) < 0
                        || CaptureTestSupport.number($0["origin_y"]) < 0
                }
                .compactMap { $0["display_id"] as? String }
        )
        XCTAssertEqual(negativeDisplayIds, Set(["external_1x_left", "external_1x_above"]))

        for caseDictionary in cases {
            let transform = try CaptureTestSupport.transform(
                from: caseDictionary,
                displays: displays
            )
            let origin = transform.display.originGlobalPt
            guard origin.x < 0 || origin.y < 0 else { continue }
            // Native pixels are measured from the capture origin, which is the
            // scoped window when the case captures one and the display otherwise.
            // Asserting against the display origin would only hold for
            // full-display cases.
            let captureOrigin = transform.window?.originGlobalPt ?? origin
            XCTAssertEqual(transform.globalToNative(captureOrigin).x, 0, accuracy: 0)
            XCTAssertEqual(transform.globalToNative(captureOrigin).y, 0, accuracy: 0)
            XCTAssertEqual(transform.nativeToGlobal(.zero).x, captureOrigin.x, accuracy: 0)
            XCTAssertEqual(transform.nativeToGlobal(.zero).y, captureOrigin.y, accuracy: 0)
            XCTAssertEqual(transform.display.globalBoundsPt.minX, origin.x, accuracy: 0)
            XCTAssertEqual(transform.display.globalBoundsPt.minY, origin.y, accuracy: 0)
        }
    }

    func testWindowOffsetsCropAndModelResizeRoundTrip() throws {
        let fixture = try CaptureTestSupport.fixture()
        let displays = try XCTUnwrap(fixture["displays"] as? [[String: Any]])
        let cases = try XCTUnwrap(fixture["coordinate_cases"] as? [[String: Any]])
        let caseDictionary = try XCTUnwrap(
            cases.first { $0["case_id"] as? String == "builtin_2x_window_crop_scale_up" }
        )
        let transform = try CaptureTestSupport.transform(
            from: caseDictionary,
            displays: displays
        )
        XCTAssertEqual(transform.display.originGlobalPt.x, 0, accuracy: 0)
        XCTAssertEqual(transform.window?.originGlobalPt.x ?? 0, 320, accuracy: 0)
        XCTAssertEqual(transform.window?.originGlobalPt.y ?? 0, 180, accuracy: 0)
        XCTAssertEqual(transform.cropNativePx.minX, 200, accuracy: 0)
        XCTAssertEqual(transform.cropNativePx.minY, 120, accuracy: 0)
        XCTAssertEqual(transform.resizeScaleX, 0.5, accuracy: 0)
        XCTAssertEqual(transform.resizeScaleY, 0.5, accuracy: 0)
        XCTAssertEqual(transform.captureOriginGlobalPt.x, 420, accuracy: 0)
        XCTAssertEqual(transform.captureOriginGlobalPt.y, 240, accuracy: 0)
        XCTAssertEqual(transform.fullNativeBoundsPx.width, 1760, accuracy: 0)
        XCTAssertEqual(transform.fullNativeBoundsPx.height, 1200, accuracy: 0)
    }

    func testRoundingErrorIsBoundedAtHalfANativePixel() throws {
        let fixture = try CaptureTestSupport.fixture()
        let policy = try XCTUnwrap(fixture["rounding_policy"] as? [String: Any])
        XCTAssertEqual(
            policy["mode"] as? String ?? "",
            "to_nearest_away_from_zero"
        )
        XCTAssertEqual(
            CaptureTestSupport.number(policy["maximum_error_native_px"]),
            Double(NativePixelRounding.maximumErrorPx),
            accuracy: 0
        )
        let roundingCases = try XCTUnwrap(policy["cases"] as? [[String: Any]])
        for roundingCase in roundingCases {
            let value = CGFloat(CaptureTestSupport.number(roundingCase["value"]))
            let expected = CGFloat(CaptureTestSupport.number(roundingCase["rounded"]))
            let rounded = NativePixelRounding.round(value)
            XCTAssertEqual(rounded, expected, accuracy: 0)
            XCTAssertLessThanOrEqual(
                NativePixelRounding.error(value),
                NativePixelRounding.maximumErrorPx
            )
            XCTAssertEqual(
                NativePixelRounding.error(value),
                CGFloat(CaptureTestSupport.number(roundingCase["error"])),
                accuracy: 1e-12
            )
        }

        let cases = try XCTUnwrap(fixture["coordinate_cases"] as? [[String: Any]])
        for caseDictionary in cases {
            let targets = try XCTUnwrap(
                caseDictionary["rounding_targets"] as? [[String: Any]]
            )
            for target in targets {
                let point = CGPoint(
                    x: CGFloat(CaptureTestSupport.number(target["native_x"])),
                    y: CGFloat(CaptureTestSupport.number(target["native_y"]))
                )
                let rounded = NativePixelRounding.round(point)
                XCTAssertEqual(
                    rounded.x,
                    CGFloat(CaptureTestSupport.number(target["rounded_x"])),
                    accuracy: 0
                )
                XCTAssertEqual(
                    rounded.y,
                    CGFloat(CaptureTestSupport.number(target["rounded_y"])),
                    accuracy: 0
                )
                XCTAssertTrue(NativePixelRounding.isWithinBound(point))
                XCTAssertLessThanOrEqual(
                    NativePixelRounding.maximumAxisError(point),
                    NativePixelRounding.maximumErrorPx
                )
            }
        }
        XCTAssertEqual(NativePixelRounding.round(2.5), 3, accuracy: 0)
        XCTAssertEqual(NativePixelRounding.round(-2.5), -3, accuracy: 0)
    }

    func testGeometryEpochAdvancesOnTopologyScaleWindowAndSpaceChanges() throws {
        let fixture = try CaptureTestSupport.fixture()
        let sequences = try XCTUnwrap(fixture["epoch_sequences"] as? [[String: Any]])
        XCTAssertGreaterThanOrEqual(sequences.count, 3)

        for sequence in sequences {
            let tracker = GeometryEpochTracker(
                initial: GeometryEpoch(CaptureTestSupport.integer(sequence["initial_epoch"])),
                clock: { 1_000 }
            )
            let steps = try XCTUnwrap(sequence["steps"] as? [[String: Any]])
            for step in steps {
                let state = try XCTUnwrap(step["state"] as? [String: Any])
                let signature = try CaptureTestSupport.signature(from: state)
                let expectedChanges = step["changes"] as? [String] ?? []
                let change = tracker.record(signature)
                if expectedChanges.isEmpty {
                    XCTAssertNil(change, "unexpected epoch change in \(sequence["sequence_id"] ?? "")")
                } else {
                    XCTAssertEqual(
                        change?.reasons.map(\.rawValue),
                        expectedChanges,
                        "reason mismatch in \(sequence["sequence_id"] ?? "")"
                    )
                }
                XCTAssertEqual(
                    tracker.current.value,
                    CaptureTestSupport.integer(step["expected_epoch"])
                )
            }
        }
    }

    func testGeometryEpochChangeInvalidatesProposalsAndApprovals() throws {
        let fixture = try CaptureTestSupport.fixture()
        let sequences = try XCTUnwrap(fixture["epoch_sequences"] as? [[String: Any]])
        let sequence = try XCTUnwrap(
            sequences.first {
                $0["sequence_id"] as? String == "moving_window_resize_and_display_reassignment"
            }
        )
        let steps = try XCTUnwrap(sequence["steps"] as? [[String: Any]])
        let baseline = try CaptureTestSupport.signature(
            from: try XCTUnwrap(steps[0]["state"] as? [String: Any])
        )
        let moved = try CaptureTestSupport.signature(
            from: try XCTUnwrap(steps[1]["state"] as? [String: Any])
        )
        let tracker = GeometryEpochTracker(
            initial: GeometryEpoch(CaptureTestSupport.integer(sequence["initial_epoch"])),
            clock: { 2_000 }
        )
        XCTAssertNil(tracker.record(baseline))
        let proposal = GeometryBoundProposal(
            proposalId: "proposal_test",
            observationHash: String(repeating: "a", count: 64),
            geometryEpoch: tracker.current
        )
        let approval = GeometryBoundApproval(
            approvalId: "approval_test",
            geometryEpoch: tracker.current
        )
        XCTAssertFalse(tracker.invalidates(proposal: proposal))
        XCTAssertFalse(tracker.invalidates(approval: approval))

        let change = try XCTUnwrap(tracker.record(moved))
        XCTAssertEqual(change.reasons, [.windowMove])
        XCTAssertTrue(tracker.invalidates(proposal: proposal))
        XCTAssertTrue(tracker.invalidates(approval: approval))
        XCTAssertEqual(tracker.history.count, 1)
    }

    func testSchemaCoordinateRecordUsesM01WireKeys() throws {
        XCTAssertEqual(
            Set(PipCaptureCoordinateRecord.CodingKeys.allCases.map(\.rawValue)),
            CoordinateTransform.wireKeys
        )
        let fixture = try CaptureTestSupport.fixture()
        let displays = try XCTUnwrap(fixture["displays"] as? [[String: Any]])
        let cases = try XCTUnwrap(fixture["coordinate_cases"] as? [[String: Any]])
        let caseDictionary = try XCTUnwrap(
            cases.first { $0["case_id"] as? String == "builtin_2x_window_crop_scale_up" }
        )
        let transform = try CaptureTestSupport.transform(
            from: caseDictionary,
            displays: displays
        )
        let record = transform.schemaCoordinateRecord()
        XCTAssertEqual(record.sourceSpace, "image_pixels")
        XCTAssertEqual(record.targetSpace, "desktop_points")
        XCTAssertEqual(record.scaleX, 0.5, accuracy: 0)
        XCTAssertEqual(record.scaleY, 0.5, accuracy: 0)
        XCTAssertEqual(record.offsetX, 420, accuracy: 0)
        XCTAssertEqual(record.offsetY, 240, accuracy: 0)
        let desktop = record.imageToDesktop(x: 0, y: 0)
        XCTAssertEqual(desktop.x, 420, accuracy: 0)
        XCTAssertEqual(desktop.y, 240, accuracy: 0)
    }

    func testFixtureCoversEveryGeometryChangeReason() throws {
        let fixture = try CaptureTestSupport.fixture()
        let sequences = try XCTUnwrap(fixture["epoch_sequences"] as? [[String: Any]])
        var reasons: Set<String> = []
        for sequence in sequences {
            for step in try XCTUnwrap(sequence["steps"] as? [[String: Any]]) {
                for change in step["changes"] as? [String] ?? [] {
                    reasons.insert(change)
                }
            }
        }
        XCTAssertEqual(
            reasons,
            Set(GeometryChangeReason.allCases.map(\.rawValue))
        )
    }
}
