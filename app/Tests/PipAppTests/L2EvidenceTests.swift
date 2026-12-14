import XCTest
import PipSchema
@testable import PipShell

final class L2EvidenceTests: XCTestCase {
    func testRequiredUnavailableStatesExplainThemselvesWithoutImplyingRecovery() {
        for reason in L2EvidenceCopy.requiredReasons {
            let explanation = L2EvidenceCopy.explanation(for: reason)
            XCTAssertEqual(explanation.reason, reason)
            XCTAssertFalse(explanation.title.isEmpty)
            XCTAssertFalse(explanation.detail.isEmpty)
            XCTAssertFalse(explanation.impliesRecoverable)
        }
        XCTAssertEqual(
            Set(L2EvidenceCopy.requiredReasons.map(\.rawValue)),
            ["pruned", "redacted_by_policy", "not_exposed", "missing_artifact"]
        )
        XCTAssertTrue(
            L2EvidenceCopy.explanation(for: .pruned).detail
                .contains("cannot be recovered")
        )
        XCTAssertTrue(
            L2EvidenceCopy.explanation(for: .redactedByPolicy).detail
                .contains("not retained")
        )
    }

    func testProviderSummaryNeverLeaksIntoTheRawReasoningField() {
        let presentation = L2ReasoningPresentation(
            provenance: .providerSummarized,
            flowType: "single_pass",
            rawText: "this must never appear",
            summaryText: "The provider summarized the decision.",
            editedText: nil
        )
        XCTAssertNil(presentation.rawText)
        XCTAssertEqual(presentation.summaryText, "The provider summarized the decision.")
        XCTAssertEqual(
            presentation.displayText,
            "The provider summarized the decision."
        )
        XCTAssertNotNil(presentation.notice)
    }

    func testRedactedByProviderHidesRawSummaryAndEdit() {
        let presentation = L2ReasoningPresentation(
            provenance: .redactedByProvider,
            flowType: "cot",
            rawText: "secret raw",
            summaryText: "secret summary",
            editedText: "secret edit"
        )
        XCTAssertNil(presentation.rawText)
        XCTAssertNil(presentation.summaryText)
        XCTAssertNil(presentation.editedText)
        XCTAssertNil(presentation.displayText)
        XCTAssertEqual(presentation.provenanceLabel, "Redacted by provider")
    }

    func testNativeThinkingAndHumanEditKeepTheirProvenance() {
        let native = L2ReasoningPresentation(
            provenance: .nativeThinking,
            flowType: "cot",
            rawText: "visible native trace",
            summaryText: nil,
            editedText: nil
        )
        XCTAssertEqual(native.displayText, "visible native trace")
        XCTAssertEqual(native.provenanceLabel, "Native thinking")

        let edited = L2ReasoningPresentation(
            provenance: .humanEdited,
            flowType: "cot",
            rawText: "original",
            summaryText: nil,
            editedText: "human corrected"
        )
        XCTAssertEqual(edited.editedText, "human corrected")
        XCTAssertEqual(edited.provenanceLabel, "Human edited")
        XCTAssertNotNil(edited.notice)
    }

    func testImageLayerEnumCoversTheFourProofViews() {
        XCTAssertEqual(
            L2ImageLayer.allCases.map(\.rawValue),
            ["raw", "masked", "model_input", "annotated"]
        )
        XCTAssertEqual(L2ImageLayer.allCases.count, 4)
    }

    func testRecordingDepthChangeIsExplicitlyFutureOnly() {
        XCTAssertTrue(PipRecordingDepth.futureOnlyNote.contains("future steps"))
        XCTAssertTrue(PipRecordingDepth.futureOnlyNote.contains("cannot be reconstructed"))
        XCTAssertEqual(PipRecordingDepth.allCases.map(\.rawValue), ["minimal", "inspect", "deep"])
    }

    func testDrawerPreservesSelectionLayerAndDepthAcrossCloseAndReopen() {
        let stepA = PipTestSupport.step(stepId: "step_a", index: 0)
        let stepB = PipTestSupport.step(stepId: "step_b", index: 1)
        var drawer = L2DrawerModel(
            runId: "run_test",
            steps: [stepA, stepB],
            imageLayer: .raw,
            recordingDepth: .minimal,
            isOpen: true
        )
        XCTAssertEqual(drawer.selectedStepId, "step_a")
        drawer.select(stepId: "step_b")
        drawer.setImageLayer(.annotated)
        drawer.setRecordingDepth(.inspect)
        drawer.close()
        XCTAssertFalse(drawer.isOpen)
        XCTAssertEqual(drawer.selectedStepId, "step_b")
        XCTAssertEqual(drawer.imageLayer, .annotated)
        XCTAssertEqual(drawer.recordingDepth, .inspect)
        drawer.reopen()
        XCTAssertTrue(drawer.isOpen)
        XCTAssertEqual(drawer.selectedStep?.stepId, "step_b")
    }

    func testRetinaCoordinateReadoutTransformsImagePixelsToDesktopPoints() throws {
        let transformJSON: [String: JSONValue] = [
            "source_space": .string("image_pixels"),
            "target_space": .string("desktop_points"),
            "scale_x": .double(2.0),
            "scale_y": .double(2.0),
            "offset_x": .double(100),
            "offset_y": .double(50)
        ]
        let transform = try PipIPCWire.object(CoordinateTransform.self, from: transformJSON)

        let targetJSON: [String: JSONValue] = [
            "coordinates": .object([
                "display_id": .string("display_main"),
                "space": .string("image_pixels"),
                "point": .object(["x": .double(50), "y": .double(25)])
            ])
        ]
        let target = try PipIPCWire.object(ProposalTarget.self, from: targetJSON)

        let readout = L2CoordinateReadout.make(
            target: target,
            transform: transform,
            backingScale: 2.0
        )
        XCTAssertEqual(readout.imagePoint?.x ?? -1, 50)
        XCTAssertEqual(readout.desktopPoint?.x ?? -1, 200)
        XCTAssertEqual(readout.desktopPoint?.y ?? -1, 100)
        XCTAssertEqual(readout.displayId ?? "", "display_main")
        XCTAssertTrue(readout.summary.contains("desktop (200.0, 100.0)"))
    }

    func testDeepActionsRequireRetainedFrozenInput() {
        let pruned = PipTestSupport.step(before: .unavailable(.pruned))
        for action in L2DeepAction.allCases {
            let availability = L2DeepActionPolicy.availability(for: action, step: pruned)
            XCTAssertFalse(availability.enabled)
            XCTAssertNotNil(availability.reason)
        }
        let retained = PipTestSupport.step(
            stepId: "step_retained",
            before: .retained(artifactId: "art_0001", sha256: PipTestSupport.repeatedHex("e"))
        )
        for action in L2DeepAction.allCases {
            let availability = L2DeepActionPolicy.availability(for: action, step: retained)
            XCTAssertTrue(availability.enabled)
            XCTAssertNotNil(availability.warning)
        }
    }
}
