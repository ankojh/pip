import CoreGraphics
import Foundation
import XCTest
import PipSchema
@testable import PipShell

final class PatchComparisonTests: XCTestCase {
    func testPatchTolerancesMatchSharedFixtures() throws {
        let fixture = try CaptureTestSupport.fixture()
        let patchFixture = try XCTUnwrap(fixture["patch_tolerance"] as? [String: Any])
        let defaultDictionary = try XCTUnwrap(patchFixture["default"] as? [String: Any])
        XCTAssertEqual(PatchComparisonTolerance.default.normalizedMADCoeiling, 0.01, accuracy: 0)
        XCTAssertEqual(PatchComparisonTolerance.default.maxChannelDeltaCeiling, 8)
        XCTAssertEqual(PatchComparisonTolerance.default.structuralDriftCeiling, 0.002, accuracy: 0)
        XCTAssertEqual(PatchComparisonTolerance.default.structuralPixelDeltaThreshold, 24)
        XCTAssertEqual(
            PatchComparisonTolerance.default.maxFrameAgeMs,
            CaptureTestSupport.integer(defaultDictionary["max_frame_age_ms"])
        )
        XCTAssertTrue(PatchComparisonTolerance.default.requireGeometryEpochMatch)

        let cases = try XCTUnwrap(patchFixture["cases"] as? [[String: Any]])
        XCTAssertGreaterThanOrEqual(cases.count, 6)
        for patchCase in cases {
            let referencePixels = try CaptureTestSupport.patchBuffer(
                from: try XCTUnwrap(patchCase["reference"] as? [String: Any])
            )
            let candidatePixels = try CaptureTestSupport.patchBuffer(
                from: try XCTUnwrap(patchCase["candidate"] as? [String: Any])
            )
            let frameAge = CaptureTestSupport.integer(patchCase["frame_age_ms"])
            let epochMatched = patchCase["geometry_epoch_matched"] as? Bool ?? false
            let candidateEpoch = epochMatched ? 3 : 4
            let reference = CaptureTestSupport.snapshot(
                pixels: referencePixels,
                geometryEpoch: 3,
                capturedAtMonotonicMs: 10_000
            )
            let candidate = CaptureTestSupport.snapshot(
                pixels: candidatePixels,
                geometryEpoch: candidateEpoch,
                capturedAtMonotonicMs: 10_000 - frameAge
            )
            let result = PatchComparisonPrimitive.compare(
                reference: reference,
                candidate: candidate,
                tolerance: .default,
                nowMonotonicMs: 10_000
            )
            let expected = try XCTUnwrap(patchCase["expected"] as? [String: Any])
            XCTAssertEqual(
                result.normalizedMAD,
                CaptureTestSupport.number(expected["normalized_mad"]),
                accuracy: 1e-12,
                "normalizedMAD mismatch in \(patchCase["case_id"] ?? "")"
            )
            XCTAssertEqual(
                result.maxChannelDelta,
                CaptureTestSupport.integer(expected["max_channel_delta"])
            )
            XCTAssertEqual(
                result.structuralDrift,
                CaptureTestSupport.number(expected["structural_drift"]),
                accuracy: 1e-12
            )
            XCTAssertEqual(result.frameAgeMs, frameAge)
            XCTAssertEqual(result.geometryEpochMatched, epochMatched)
            XCTAssertEqual(
                result.withinTolerance,
                expected["within_tolerance"] as? Bool ?? false,
                "tolerance mismatch in \(patchCase["case_id"] ?? "")"
            )
            XCTAssertTrue(result.sizeMatched)
            XCTAssertEqual(
                candidate.patchPixels.lumaMean,
                CaptureTestSupport.number(expected["luma_mean"]),
                accuracy: 1e-9
            )
        }
    }

    func testIdenticalPatchIsWithinTolerance() throws {
        let pixels = try PatchPixelBuffer(
            width: 2,
            height: 2,
            rgba: [100, 120, 140, 255] + [100, 120, 140, 255]
                + [100, 120, 140, 255] + [100, 120, 140, 255]
        )
        let reference = CaptureTestSupport.snapshot(pixels: pixels)
        let candidate = CaptureTestSupport.snapshot(pixels: pixels)
        let result = PatchComparisonPrimitive.compare(
            reference: reference,
            candidate: candidate,
            nowMonotonicMs: 10_100
        )
        XCTAssertTrue(result.withinTolerance)
        XCTAssertTrue(result.sizeMatched)
        XCTAssertTrue(result.geometryEpochMatched)
        XCTAssertEqual(result.normalizedMAD, 0, accuracy: 0)
        XCTAssertEqual(result.maxChannelDelta, 0)
        XCTAssertEqual(result.structuralDrift, 0, accuracy: 0)
        XCTAssertEqual(result.frameAgeMs, 100)
    }

    func testStructuralDriftExceedsTolerance() throws {
        let fixture = try CaptureTestSupport.fixture()
        let patchFixture = try XCTUnwrap(fixture["patch_tolerance"] as? [String: Any])
        let cases = try XCTUnwrap(patchFixture["cases"] as? [[String: Any]])
        let structural = try XCTUnwrap(
            cases.first { $0["case_id"] as? String == "structural_shift" }
        )
        let referencePixels = try CaptureTestSupport.patchBuffer(
            from: try XCTUnwrap(structural["reference"] as? [String: Any])
        )
        let candidatePixels = try CaptureTestSupport.patchBuffer(
            from: try XCTUnwrap(structural["candidate"] as? [String: Any])
        )
        let result = PatchComparisonPrimitive.compare(
            reference: CaptureTestSupport.snapshot(pixels: referencePixels),
            candidate: CaptureTestSupport.snapshot(
                pixels: candidatePixels,
                capturedAtMonotonicMs: 9_900
            ),
            nowMonotonicMs: 10_000
        )
        XCTAssertFalse(result.withinTolerance)
        XCTAssertEqual(result.structuralDrift, 0.25, accuracy: 0)
        XCTAssertEqual(result.maxChannelDelta, 60)
        XCTAssertGreaterThan(
            result.normalizedMAD,
            PatchComparisonTolerance.default.normalizedMADCoeiling
        )
    }

    func testStaleOrEpochMismatchedPatchIsOutsideTolerance() throws {
        let fixture = try CaptureTestSupport.fixture()
        let patchFixture = try XCTUnwrap(fixture["patch_tolerance"] as? [String: Any])
        let cases = try XCTUnwrap(patchFixture["cases"] as? [[String: Any]])
        let pixels = try PatchPixelBuffer(
            width: 1,
            height: 1,
            rgba: [100, 120, 140, 255]
        )

        let stale = PatchComparisonPrimitive.compare(
            reference: CaptureTestSupport.snapshot(pixels: pixels),
            candidate: CaptureTestSupport.snapshot(
                pixels: pixels,
                capturedAtMonotonicMs: 9_100
            ),
            nowMonotonicMs: 10_000
        )
        XCTAssertEqual(stale.frameAgeMs, 900)
        XCTAssertFalse(stale.withinTolerance)

        let mismatched = PatchComparisonPrimitive.compare(
            reference: CaptureTestSupport.snapshot(pixels: pixels, geometryEpoch: 3),
            candidate: CaptureTestSupport.snapshot(pixels: pixels, geometryEpoch: 4),
            nowMonotonicMs: 10_050
        )
        XCTAssertFalse(mismatched.geometryEpochMatched)
        XCTAssertFalse(mismatched.withinTolerance)

        let staleCase = try XCTUnwrap(
            cases.first { $0["case_id"] as? String == "stale_patch" }
        )
        let epochCase = try XCTUnwrap(
            cases.first { $0["case_id"] as? String == "epoch_mismatch" }
        )
        XCTAssertNotNil(staleCase["expected"] as? [String: Any])
        XCTAssertNotNil(epochCase["expected"] as? [String: Any])
    }

    func testPatchDimensionMismatchIsOutsideTolerance() throws {
        let small = try PatchPixelBuffer(
            width: 2,
            height: 2,
            rgba: [UInt8](repeating: 10, count: 16)
        )
        let large = try PatchPixelBuffer(
            width: 3,
            height: 3,
            rgba: [UInt8](repeating: 10, count: 36)
        )
        let result = PatchComparisonPrimitive.compare(
            reference: CaptureTestSupport.snapshot(pixels: small),
            candidate: CaptureTestSupport.snapshot(pixels: large),
            nowMonotonicMs: 10_050
        )
        XCTAssertFalse(result.sizeMatched)
        XCTAssertFalse(result.withinTolerance)
        XCTAssertEqual(result.normalizedMAD, 1, accuracy: 0)
        XCTAssertEqual(result.maxChannelDelta, 255)
        XCTAssertEqual(result.structuralDrift, 1, accuracy: 0)
    }

    func testStabilitySnapshotWireKeysMatchM01Contracts() throws {
        let pixels = try PatchPixelBuffer(
            width: 1,
            height: 1,
            rgba: [100, 120, 140, 255]
        )
        let snapshot = CaptureTestSupport.snapshot(pixels: pixels)
        let data = try JSONEncoder().encode(snapshot)
        let dictionary = try XCTUnwrap(
            JSONSerialization.jsonObject(with: data) as? [String: Any]
        )
        let expectedKeys: Set<String> = [
            "observation_hash",
            "captured_at_monotonic_ms",
            "max_frame_age_ms",
            "geometry_epoch",
            "display_id",
            "frontmost_app_bundle_id",
            "frontmost_window_id",
            "focus_state",
            "target_patch_rect",
            "target_patch_hash",
            "target_patch_luma_mean",
            "patch_pixels"
        ]
        XCTAssertEqual(Set(dictionary.keys), expectedKeys)
        XCTAssertEqual(dictionary["focus_state"] as? String ?? "", FocusState.focused.rawValue)
        XCTAssertEqual(dictionary["geometry_epoch"] as? Int ?? -1, 3)
        XCTAssertNotNil(dictionary["patch_pixels"] as? [String: Any])
    }

    func testStabilitySnapshotCarriesBoundedPatchPixelsAndLumaMean() throws {
        let display = try CaptureTestSupport.sampleDisplay(
            displayId: "disp_stability",
            nativeSize: CGSize(width: 8, height: 8),
            backingScale: 1
        )
        let frame = try CaptureTestSupport.frame(
            image: try CaptureTestSupport.stripedImage(width: 4, height: 4),
            display: display,
            crop: CGRect(x: 0, y: 0, width: 4, height: 4),
            capturedAtMonotonicMs: 1_500
        )
        let frontmost = PipFrontmostWindowObservation(
            appBundleId: "com.example.invented.app",
            windowId: "win_invented_001",
            focusState: .focused
        )
        let snapshot = try StabilitySnapshotBuilder.snapshot(
            from: frame,
            frontmost: frontmost
        )
        XCTAssertEqual(snapshot.observationHash, frame.observationHash)
        XCTAssertEqual(snapshot.displayId, "disp_stability")
        XCTAssertEqual(snapshot.geometryEpoch, frame.geometryEpoch.value)
        XCTAssertEqual(snapshot.capturedAtMonotonicMs, 1_500)
        XCTAssertEqual(snapshot.maxFrameAgeMs, frame.maxFrameAgeMs)
        XCTAssertEqual(snapshot.targetPatchRect, CapturePatchRect(frame.cropRectNativePx))
        XCTAssertEqual(snapshot.patchPixels.width, 4)
        XCTAssertEqual(snapshot.patchPixels.height, 4)
        XCTAssertEqual(snapshot.targetPatchHash, snapshot.patchPixels.sha256Hex)
        XCTAssertEqual(
            snapshot.targetPatchLumaMean,
            snapshot.patchPixels.lumaMean,
            accuracy: 0
        )
        XCTAssertEqual(snapshot.frontmostAppBundleId, "com.example.invented.app")
        XCTAssertEqual(snapshot.frontmostWindowId, "win_invented_001")
        XCTAssertEqual(snapshot.focusState, .focused)
        XCTAssertEqual(PatchPixelBuffer.maximumPixels, 256 * 256)
        XCTAssertThrowsError(
            try PatchPixelBuffer(
                width: 257,
                height: 256,
                rgba: [UInt8](repeating: 0, count: 257 * 256 * 4)
            )
        ) { error in
            XCTAssertEqual(
                error as? PatchPixelBufferError,
                .tooManyPixels(width: 257, height: 256, maximum: 65_536)
            )
        }
    }

    func testLumaMeanUsesRec709Weights() throws {
        let dark = try PatchPixelBuffer(width: 1, height: 1, rgba: [0, 0, 0, 255])
        XCTAssertEqual(dark.lumaMean, 0, accuracy: 0)
        let white = try PatchPixelBuffer(width: 1, height: 1, rgba: [255, 255, 255, 255])
        // The Rec. 709 weights sum to 1.0 only in exact arithmetic; summing the
        // three binary-FP products lands a few ULPs below 255 on arm64, where the
        // compiler contracts them into fused multiply-adds.
        XCTAssertEqual(white.lumaMean, 255, accuracy: 1e-9)
        let mixed = try PatchPixelBuffer(width: 1, height: 1, rgba: [128, 64, 32, 255])
        XCTAssertEqual(mixed.lumaMean, 75.296, accuracy: 1e-9)
    }
}
