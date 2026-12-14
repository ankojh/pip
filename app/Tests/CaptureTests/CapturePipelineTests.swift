import CoreGraphics
import XCTest
import PipSchema
@testable import PipShell

final class CapturePipelineTests: XCTestCase {
    func testScreenCaptureKitExclusionPlanCoversEveryRegisteredPipWindow() {
        let registry = PipCaptureExclusionRegistry(clock: { 0 })
        registry.register(
            windowNumber: 77,
            role: .l0Bar,
            frame: CGRect(x: 10, y: 10, width: 420, height: 48)
        )
        registry.register(
            windowNumber: 88,
            role: .l3Inspector,
            frame: CGRect(x: 20, y: 20, width: 600, height: 400)
        )

        let complete = PipCaptureExclusionPlan.make(
            registry: registry,
            filterExcluded: [77],
            absent: [88]
        )
        XCTAssertTrue(complete.isComplete)
        XCTAssertEqual(complete.registeredWindowNumbers, [77, 88])
        XCTAssertEqual(complete.filterExcludedWindowNumbers, [77])
        XCTAssertEqual(complete.absentFromShareableContentWindowNumbers, [88])
        XCTAssertTrue(complete.missingWindowNumbers.isEmpty)

        let incomplete = PipCaptureExclusionPlan.make(
            registry: registry,
            filterExcluded: [77],
            absent: []
        )
        XCTAssertFalse(incomplete.isComplete)
        XCTAssertEqual(incomplete.missingWindowNumbers, [88])

        let inconsistent = PipCaptureExclusionPlan.make(
            registered: [77],
            filterExcluded: [77, 999],
            absent: []
        )
        XCTAssertFalse(inconsistent.isComplete)
        XCTAssertEqual(inconsistent.unexpectedWindowNumbers, [999])
    }

    func testPipelineExcludesAllRegisteredPipWindowsFromShareableContent() async throws {
        let display = try CaptureTestSupport.sampleDisplay(
            displayId: "disp_pipeline",
            nativeSize: CGSize(width: 8, height: 8),
            backingScale: 2,
            origin: CGPoint(x: -4, y: -6)
        )
        let registry = PipCaptureExclusionRegistry(clock: { 0 })
        registry.register(
            windowNumber: 77,
            role: .l0Bar,
            frame: CGRect(x: -4, y: -6, width: 4, height: 4)
        )
        registry.register(
            windowNumber: 88,
            role: .l1Popover,
            frame: CGRect(x: -2, y: -4, width: 2, height: 2)
        )
        let raw = CaptureTestRawCapturer(
            image: try CaptureTestSupport.stripedImage(width: 8, height: 8)
        )
        let pipeline = makePipeline(
            display: display,
            registry: registry,
            raw: raw
        )

        let frame = try await pipeline.capture(
            PipCaptureRequest(
                target: .display(displayId: display.displayId),
                geometryEpoch: GeometryEpoch(3)
            )
        )
        XCTAssertEqual(frame.permissionStatus, .authorized)
        XCTAssertEqual(frame.filterExcludedWindowNumbers, [77, 88])
        XCTAssertTrue(frame.absentFromShareableContentWindowNumbers.isEmpty)
        XCTAssertEqual(frame.maskedRegions.count, 0)
        XCTAssertEqual(frame.maskVersion, SensitiveRegionPolicy.maskVersion)
        XCTAssertEqual(frame.evidenceClass, PipCaptureEvidence.synthetic)
        XCTAssertEqual(raw.receivedCrop, CGRect(x: 0, y: 0, width: 8, height: 8))
        XCTAssertEqual(
            raw.receivedTarget,
            CaptureTarget.display(displayId: display.displayId)
        )
        XCTAssertEqual(frame.nativeSizePx, CGSize(width: 8, height: 8))
        XCTAssertEqual(frame.observationHash.count, 64)
        let transform = try frame.coordinateTransform(
            modelSizePx: CGSize(width: 4, height: 4)
        )
        XCTAssertEqual(transform.display.displayId, display.displayId)
        XCTAssertEqual(transform.cropNativePx, CGRect(x: 0, y: 0, width: 8, height: 8))
        XCTAssertEqual(transform.resizeScaleX, 0.5, accuracy: 0)
    }

    func testPipelineRejectsBlankStaleUnauthorizedAndEpochMismatchedCaptures() {
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(permission: .denied)
            )
        ) { error in
            XCTAssertEqual(error as? PipCaptureError, .unauthorized(.denied))
        }
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(permission: .revokedMidRun)
            )
        ) { error in
            XCTAssertEqual(error as? PipCaptureError, .permissionRevokedMidRun)
        }
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(
                    statistics: PipFrameStatistics(
                        sampledPixelCount: 64,
                        distinctLumaCount: 1,
                        lumaMean: 20,
                        lumaVariance: 0
                    )
                )
            )
        ) { error in
            XCTAssertEqual(error as? PipCaptureError, .blankFrame)
        }
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(capturedAt: 1_000, now: 1_600)
            )
        ) { error in
            XCTAssertEqual(
                error as? PipCaptureError,
                .staleFrame(ageMs: 600, maxFrameAgeMs: 500)
            )
        }
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(
                    expectedEpoch: GeometryEpoch(3),
                    frameEpoch: GeometryEpoch(4)
                )
            )
        ) { error in
            XCTAssertEqual(
                error as? PipCaptureError,
                .geometryEpochMismatch(expected: 3, actual: 4)
            )
        }
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(capturedAt: 2_000, now: 1_000)
            )
        ) { error in
            switch error as? PipCaptureError {
            case .invalidRequest?:
                break
            default:
                XCTFail("expected invalidRequest, got \(error)")
            }
        }
        let missingPlan = PipCaptureExclusionPlan.make(
            registered: [77],
            filterExcluded: [],
            absent: []
        )
        XCTAssertThrowsError(
            try PipCaptureValidator.validate(
                CaptureTestSupport.validationInput(plan: missingPlan)
            )
        ) { error in
            XCTAssertEqual(
                error as? PipCaptureError,
                .exclusionIncomplete(missingWindowNumbers: [77])
            )
        }
    }

    func testScopedPipOverlayWindowIsRejected() async throws {
        let display = try CaptureTestSupport.sampleDisplay()
        let window = try CaptureWindowGeometry(
            windowId: "77",
            windowNumber: 77,
            displayId: display.displayId,
            originGlobalPt: .zero,
            sizePt: CGSize(width: 4, height: 4)
        )
        let registry = PipCaptureExclusionRegistry(clock: { 0 })
        registry.register(
            windowNumber: 77,
            role: .l0Bar,
            frame: CGRect(x: 0, y: 0, width: 4, height: 4)
        )
        let raw = CaptureTestRawCapturer(
            image: try CaptureTestSupport.stripedImage(width: 8, height: 8)
        )
        let pipeline = makePipeline(
            display: display,
            window: window,
            registry: registry,
            raw: raw
        )
        do {
            _ = try await pipeline.capture(
                PipCaptureRequest(
                    target: .window(windowId: "77"),
                    geometryEpoch: GeometryEpoch(3)
                )
            )
            XCTFail("a Pip overlay must never be a capture target")
        } catch let error as PipCaptureError {
            XCTAssertEqual(error, .scopedWindowIsPipOverlay(windowNumber: 77))
        }
    }

    func testRevokingScreenRecordingMidRunHaltsCaptureWithoutCrashing() async throws {
        let display = try CaptureTestSupport.sampleDisplay()
        let probe = CaptureTestPermissionProbe(preflight: true)
        var halts: [ScreenRecordingHalt] = []
        let controller = ScreenRecordingPermissionController(
            probe: probe,
            clock: { 1_100 },
            onCaptureHalted: { halt in
                halts.append(halt)
            }
        )
        XCTAssertEqual(controller.beginRun(), .authorized)
        let raw = CaptureTestRawCapturer(
            image: try CaptureTestSupport.stripedImage(width: 8, height: 8)
        )
        raw.onCapture = {
            probe.preflightResult = false
        }
        let pipeline = makePipeline(
            display: display,
            registry: PipCaptureExclusionRegistry(clock: { 0 }),
            raw: raw,
            controller: controller
        )
        do {
            _ = try await pipeline.capture(
                PipCaptureRequest(
                    target: .display(displayId: display.displayId),
                    geometryEpoch: GeometryEpoch(3)
                )
            )
            XCTFail("a revoked permission must not return a frame")
        } catch let error as PipCaptureError {
            XCTAssertEqual(error, .permissionRevokedMidRun)
        }
        XCTAssertEqual(controller.status, .revokedMidRun)
        XCTAssertEqual(halts.count, 1)
        XCTAssertEqual(halts.first?.reason, .revokedMidRun)
        XCTAssertFalse(controller.recoveryGuidance.canPromptAgain)
        XCTAssertTrue(
            controller.recoveryGuidance.headline.contains("revoked")
        )
        XCTAssertFalse(controller.fallback.liveCaptureAvailable)
        XCTAssertTrue(controller.fallback.syntheticWorldsAvailable)
    }

    func testCaptureRejectsImageThatIsNotNativeResolution() async throws {
        let display = try CaptureTestSupport.sampleDisplay(
            nativeSize: CGSize(width: 8, height: 8),
            backingScale: 1
        )
        let raw = CaptureTestRawCapturer(
            image: try CaptureTestSupport.stripedImage(width: 4, height: 4)
        )
        let pipeline = makePipeline(
            display: display,
            registry: PipCaptureExclusionRegistry(clock: { 0 }),
            raw: raw
        )
        do {
            _ = try await pipeline.capture(
                PipCaptureRequest(
                    target: .display(displayId: display.displayId),
                    geometryEpoch: GeometryEpoch(3)
                )
            )
            XCTFail("a scaled capture must not pass as native resolution")
        } catch let error as PipCaptureError {
            XCTAssertEqual(
                error,
                .unexpectedImageSize(
                    expected: CGSize(width: 8, height: 8),
                    actual: CGSize(width: 4, height: 4)
                )
            )
        }
    }

    func testPixelExclusionAuditDetectsSentinelPixels() throws {
        let display = try CaptureTestSupport.sampleDisplay(
            nativeSize: CGSize(width: 8, height: 8),
            backingScale: 1
        )
        let registry = PipCaptureExclusionRegistry(clock: { 0 })
        registry.register(
            windowNumber: 77,
            role: .l0Bar,
            frame: CGRect(x: 2, y: 2, width: 2, height: 2)
        )
        let cleanFrame = try CaptureTestSupport.frame(
            image: try CaptureTestSupport.image(width: 8, height: 8),
            display: display
        )
        let clean = try PipPixelExclusionAudit.audit(
            frame: cleanFrame,
            registry: registry
        )
        XCTAssertTrue(clean.passes)
        XCTAssertEqual(clean.totalSentinelPixels, 0)
        XCTAssertEqual(clean.regions.first?.status, .sampledClear)
        XCTAssertGreaterThan(clean.totalSampledPixels, 0)

        var raster = try PipRGBAImage(
            width: 8,
            height: 8,
            pixel: PipRGBAPixel(red: 40, green: 50, blue: 60)
        )
        raster.fill(
            rect: CGRect(x: 2, y: 2, width: 2, height: 2),
            with: PipRGBAPixel(red: 255, green: 0, blue: 255)
        )
        let contaminatedFrame = try CaptureTestSupport.frame(
            image: try raster.makeCGImage(),
            display: display
        )
        let contaminated = try PipPixelExclusionAudit.audit(
            frame: contaminatedFrame,
            registry: registry
        )
        XCTAssertFalse(contaminated.passes)
        XCTAssertEqual(contaminated.totalSentinelPixels, 4)
        XCTAssertEqual(contaminated.regions.first?.status, .sentinelFound)
    }

    func testPixelExclusionAuditReportsVacuousAuditHonestly() throws {
        let display = try CaptureTestSupport.sampleDisplay(
            nativeSize: CGSize(width: 8, height: 8),
            backingScale: 1
        )
        let frame = try CaptureTestSupport.frame(
            image: try CaptureTestSupport.image(width: 8, height: 8),
            display: display
        )
        let report = try PipPixelExclusionAudit.audit(
            frame: frame,
            registry: PipCaptureExclusionRegistry(clock: { 0 })
        )
        XCTAssertFalse(report.passes)
        XCTAssertEqual(report.totalSampledPixels, 0)
        XCTAssertTrue(report.note.contains("vacuous"))
    }

    func testSharingTypeAloneIsNotCaptureExclusionProof() {
        XCTAssertTrue(PipCaptureExclusionPolicy.sharingTypeIsNotProof)
        XCTAssertTrue(PipCaptureExclusionPolicy.proofNote.contains("sharingType"))
        XCTAssertTrue(PipCaptureExclusionPolicy.proofNote.contains("not proof"))
        XCTAssertTrue(PipCaptureExclusionPolicy.proofNote.contains("sentinel"))
    }

    func testPatchCaptureReturnsBoundedStabilitySnapshot() async throws {
        let display = try CaptureTestSupport.sampleDisplay(
            displayId: "disp_patch",
            nativeSize: CGSize(width: 8, height: 8),
            backingScale: 1
        )
        let raw = CaptureTestRawCapturer(
            image: try CaptureTestSupport.stripedImage(width: 2, height: 2)
        )
        let pipeline = makePipeline(
            display: display,
            registry: PipCaptureExclusionRegistry(clock: { 0 }),
            raw: raw
        )
        let patchRect = CGRect(x: 2, y: 2, width: 2, height: 2)
        let snapshot = try await pipeline.captureStabilitySnapshot(
            PipStabilityPatchRequest(
                target: .display(displayId: display.displayId),
                geometryEpoch: GeometryEpoch(3),
                patchNativePx: patchRect,
                frontmost: PipFrontmostWindowObservation(
                    appBundleId: "com.example.invented.app",
                    windowId: "win_invented_001",
                    focusState: .focused
                )
            )
        )
        XCTAssertEqual(raw.receivedCrop, patchRect)
        XCTAssertEqual(snapshot.displayId, "disp_patch")
        XCTAssertEqual(snapshot.geometryEpoch, 3)
        XCTAssertEqual(snapshot.maxFrameAgeMs, CaptureTiming.defaultMaxFrameAgeMs)
        XCTAssertEqual(snapshot.patchPixels.width, 2)
        XCTAssertEqual(snapshot.patchPixels.height, 2)
        XCTAssertEqual(snapshot.targetPatchRect, CapturePatchRect(patchRect))
        XCTAssertEqual(snapshot.targetPatchHash.count, 64)
        XCTAssertGreaterThan(snapshot.targetPatchLumaMean, 0)
        XCTAssertEqual(snapshot.frontmostAppBundleId, "com.example.invented.app")
        XCTAssertEqual(snapshot.frontmostWindowId, "win_invented_001")
        XCTAssertEqual(snapshot.focusState, .focused)
    }

    func testRGBAImageRoundTripPreservesTopLeftRows() throws {
        let dark = PipRGBAPixel(red: 40, green: 50, blue: 60)
        let bright = PipRGBAPixel(red: 200, green: 210, blue: 220)
        var raster = try PipRGBAImage(width: 2, height: 2, pixel: dark)
        raster.fill(rect: CGRect(x: 0, y: 0, width: 1, height: 1), with: bright)
        let decoded = try PipRGBAImage.from(image: raster.makeCGImage())
        XCTAssertEqual(decoded.pixel(x: 0, y: 0), bright)
        XCTAssertEqual(decoded.pixel(x: 1, y: 0), dark)
        XCTAssertEqual(decoded.pixel(x: 0, y: 1), dark)
        XCTAssertEqual(decoded.pixel(x: 1, y: 1), dark)
    }

    func testFrameStatisticsRejectAUniformBlankImage() throws {
        let blank = try PipFrameStatisticsSampler.statistics(
            of: CaptureTestSupport.image(width: 8, height: 8)
        )
        XCTAssertTrue(blank.isBlank)
        XCTAssertEqual(blank.distinctLumaCount, 1)
        let visible = try PipFrameStatisticsSampler.statistics(
            of: CaptureTestSupport.stripedImage(width: 8, height: 8)
        )
        XCTAssertFalse(visible.isBlank)
        XCTAssertGreaterThan(visible.distinctLumaCount, 1)
    }

    func testSystemGeometryProviderRejectsMalformedDisplayIds() {
        let provider = PipSystemCaptureGeometryProvider()
        XCTAssertThrowsError(try provider.display(displayId: "not-a-display"))
        XCTAssertThrowsError(try provider.window(windowId: "not-a-window"))
    }

    func testPatchRequestRejectsUnboundedPatchBeforeCapture() {
        let request = PipStabilityPatchRequest(
            target: .activeDisplay,
            geometryEpoch: GeometryEpoch(3),
            patchNativePx: CGRect(x: 0, y: 0, width: 512, height: 512),
            frontmost: PipFrontmostWindowObservation(
                appBundleId: "com.example.invented.app",
                windowId: "win_invented_001",
                focusState: .focused
            )
        )
        XCTAssertThrowsError(try request.validate())
    }

    // MARK: Helpers

    private func makePipeline(
        display: CaptureDisplayGeometry,
        window: CaptureWindowGeometry? = nil,
        registry: PipCaptureExclusionRegistry,
        raw: CaptureTestRawCapturer,
        controller: ScreenRecordingPermissionController? = nil
    ) -> PipCapturePipeline {
        let permissionController = controller ?? ScreenRecordingPermissionController(
            probe: CaptureTestPermissionProbe(preflight: true),
            clock: { 1_100 }
        )
        let secureInput = CaptureTestSecureInputProbe()
        return PipCapturePipeline(
            permissionController: permissionController,
            exclusionRegistry: registry,
            geometryProvider: CaptureTestGeometryProvider(
                displayGeometry: display,
                windowGeometry: window
            ),
            epochTracker: GeometryEpochTracker(
                initial: GeometryEpoch(3),
                clock: { 1_100 }
            ),
            rawCapturer: raw,
            secureEventInputProbe: secureInput,
            accessibilityProvider: { .notDetermined },
            userExcludedRegionsProvider: { [] },
            clock: { 1_100 },
            frameIdProvider: { "cap_test" }
        )
    }
}
