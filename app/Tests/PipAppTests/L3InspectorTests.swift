// L3 Stage Tuning Inspector tests (M1·3).
//
// These exercise the pure catalog model and the presentation records headlessly:
// stage caps, requested vs. effective resolution, disabled capability reasons,
// paused-only Apply Next Step, draft diff/reset, blocked replay and the flat fork
// preview the engine exports. No window server, no desktop input, no model call.

import Foundation
import PipSchema
import XCTest
@testable import PipShell

final class L3InspectorTests: XCTestCase {
    private func resolutionReport(
        _ resolutions: [[String: Any]]
    ) throws -> L3ResolutionReport {
        let document: [String: Any] = [
            "catalog_version": "1.0.0",
            "profile_id": "default",
            "adapter_id": "reference:pixel-baseline",
            "registry_key": "reference_cpu:pip/reference-pixel-baseline@1::fp32",
            "resolutions": resolutions
        ]
        let data = try JSONSerialization.data(withJSONObject: document)
        return try JSONDecoder().decode(L3ResolutionReport.self, from: data)
    }

    private func resolution(
        itemId: String,
        label: String,
        stage: String,
        status: String,
        requested: Any = NSNull(),
        effective: Any = NSNull(),
        reason: String? = nil,
        absentReason: String? = nil,
        capability: String? = nil
    ) -> [String: Any] {
        [
            "item_id": itemId,
            "label": label,
            "stage": stage,
            "disclosure_level": "L3_common",
            "status": status,
            "requested_value": requested,
            "effective_value": effective,
            "reason": reason ?? NSNull(),
            "absent_reason": absentReason ?? NSNull(),
            "capability": capability ?? NSNull()
        ]
    }

    // MARK: Catalog

    func testCatalogDocumentDecodesEveryControlAndStage() throws {
        let model = L3CatalogModel.builtIn()
        XCTAssertTrue(model.isAvailable)
        XCTAssertEqual(model.catalogVersion, "1.0.0")
        XCTAssertEqual(model.document.controls.count, 12)
        XCTAssertEqual(
            model.stages.map(\.stage),
            [.perception, .reasoning, .execution]
        )
        for descriptor in model.stages {
            XCTAssertEqual(
                descriptor.commonCount,
                model.commonControls(for: descriptor.stage).count
            )
            XCTAssertEqual(
                descriptor.advancedCount,
                model.advancedControls(for: descriptor.stage).count
            )
        }
        XCTAssertEqual(
            model.document.actionFooter.map(\.actionId),
            [
                "predict_only",
                "apply_next_step",
                "save_profile",
                "reset_field",
                "reset_stage"
            ]
        )
    }

    func testCommonControlsNeverExceedFivePerStage() throws {
        let model = L3CatalogModel.builtIn()
        XCTAssertTrue(L3StageCapAudit.audit(model.document).isEmpty)
        XCTAssertEqual(L3StageCapAudit.maxCommonControlsPerStage, 5)
        for descriptor in model.stages {
            let common = model.commonControls(for: descriptor.stage)
            XCTAssertLessThanOrEqual(common.count, 5)
            XCTAssertFalse(common.isEmpty)
            XCTAssertTrue(
                common.allSatisfy {
                    $0.disclosureLevel == .l1 || $0.disclosureLevel == .l3Common
                }
            )
        }
        XCTAssertEqual(
            model.advancedControls(for: .perception).map(\.itemId),
            ["perception.compression_format", "perception.jpeg_quality"]
        )
        XCTAssertEqual(
            model.advancedControls(for: .reasoning).map(\.itemId),
            ["reasoning.top_p"]
        )
    }

    // MARK: Requested vs. effective

    func testRequestedVersusEffectiveResolution() throws {
        var model = L3CatalogModel.builtIn()
        let report = try resolutionReport([
            resolution(
                itemId: "perception.input_resolution",
                label: "Input Resolution",
                stage: "perception",
                status: "capped",
                requested: 2048,
                effective: 1024,
                reason: "requested 2048 px exceeds the probed vision limit of 1024 px",
                capability: "vision_max_resolution"
            )
        ])
        model.apply(resolution: report)
        XCTAssertEqual(model.status(for: "perception.input_resolution"), .capped)
        XCTAssertEqual(
            model.resolution(for: "perception.input_resolution")?.requestedValue,
            .int(2048)
        )
        XCTAssertEqual(
            model.effectiveValue(for: "perception.input_resolution"),
            .int(1024)
        )
        XCTAssertTrue(model.isEnabled("perception.input_resolution"))
    }

    func testDisabledControlCarriesCapabilityReason() throws {
        var model = L3CatalogModel.builtIn()
        let report = try resolutionReport([
            resolution(
                itemId: "reasoning.effort",
                label: "Reasoning Effort",
                stage: "reasoning",
                status: "disabled",
                requested: "high",
                reason: "the probe did not prove exposed_thinking_tokens",
                absentReason: "not_exposed",
                capability: "exposed_thinking_tokens"
            )
        ])
        model.apply(resolution: report)
        XCTAssertFalse(model.isEnabled("reasoning.effort"))
        XCTAssertEqual(model.status(for: "reasoning.effort"), .disabled)
        let reason = try XCTUnwrap(model.disabledReason(for: "reasoning.effort"))
        XCTAssertTrue(reason.contains("exposed_thinking_tokens"))
        XCTAssertEqual(
            model.resolution(for: "reasoning.effort")?.absentReason,
            .notExposed
        )
        // Unbuilt execution modes stay visible with their milestone reason.
        let autoReason = try XCTUnwrap(
            model.unavailableChoiceReason(for: "runtime.execution_mode", choice: "auto")
        )
        XCTAssertTrue(autoReason.contains("M3"))
        let stepReason = try XCTUnwrap(
            model.unavailableChoiceReason(for: "runtime.execution_mode", choice: "step")
        )
        XCTAssertTrue(stepReason.contains("M2"))
    }

    // MARK: Footer

    func testApplyNextStepRequiresPaused() {
        let model = L3CatalogModel.builtIn()
        let running = model.footerAvailability(isPaused: false)
        let applyRunning = running.first { $0.actionId == "apply_next_step" }
        XCTAssertEqual(applyRunning?.enabled, false)
        XCTAssertTrue(applyRunning?.reason?.contains("paused") ?? false)

        let paused = model.footerAvailability(isPaused: true)
        let applyPaused = paused.first { $0.actionId == "apply_next_step" }
        XCTAssertEqual(applyPaused?.enabled, true)
        XCTAssertNil(applyPaused?.reason)
    }

    func testFooterSeparatesPredictOnlyApplySaveAndReset() {
        let model = L3CatalogModel.builtIn()
        let actions = model.document.actionFooter
        XCTAssertEqual(
            actions.map(\.actionId),
            [
                "predict_only",
                "apply_next_step",
                "save_profile",
                "reset_field",
                "reset_stage"
            ]
        )
        let predict = actions.first { $0.actionId == "predict_only" }
        XCTAssertEqual(predict?.label, "Predict Only (No Desktop Input)")
        XCTAssertEqual(predict?.dispatchesInput, false)
        XCTAssertEqual(predict?.requiresPaused, false)
        XCTAssertTrue(actions.allSatisfy { !$0.dispatchesInput })

        let blocked = model.footerAvailability(
            isPaused: true,
            frozenInputAvailable: false
        )
        let predictBlocked = blocked.first { $0.actionId == "predict_only" }
        XCTAssertEqual(predictBlocked?.enabled, false)
        XCTAssertTrue(predictBlocked?.reason?.contains("Inspect") ?? false)
    }

    // MARK: Diff and reset

    func testProfileDiffAndReset() {
        var model = L3CatalogModel.builtIn()
        XCTAssertFalse(model.isModified)
        XCTAssertTrue(model.setValue(.int(4), for: "perception.frame_history"))
        XCTAssertTrue(model.isModified)
        XCTAssertEqual(model.modifiedCount, 1)
        XCTAssertEqual(model.modifiedBadge, "Modified · 1")
        let change = model.diff().changes.first
        XCTAssertEqual(change?.itemId, "perception.frame_history")
        XCTAssertEqual(change?.before, .int(1))
        XCTAssertEqual(change?.after, .int(4))
        XCTAssertTrue(change?.summary.contains("Frame History") ?? false)

        model.resetField("perception.frame_history")
        XCTAssertFalse(model.isModified)

        XCTAssertTrue(model.setValue(.int(5), for: "perception.frame_history"))
        XCTAssertTrue(model.setValue(.string("high"), for: "reasoning.effort"))
        model.resetStage(.reasoning)
        XCTAssertEqual(model.diff().modifiedIds, ["perception.frame_history"])
        model.resetAll()
        XCTAssertFalse(model.isModified)
    }

    // MARK: Blocked replay

    func testBlockedReplayOffersInspectRecording() {
        let notice = L3BlockedReplayNotice(
            reason: .pruned,
            detail: "Step step_1 was recorded without retained pixels."
        )
        XCTAssertTrue(notice.suggestion.contains("Inspect"))
        XCTAssertTrue(notice.suggestion.contains("cannot be reconstructed"))
        XCTAssertTrue(notice.canSwitchToInspect)
        XCTAssertTrue(notice.title.contains("pruned"))

        let state = L3ForkPreviewState.blocked(notice)
        XCTAssertEqual(state.blockedNotice, notice)
        XCTAssertNil(state.comparison)
    }

    func testForkPreviewDecodesPythonPresentation() throws {
        let payload: [String: Any] = [
            "baseline_label": "baseline",
            "baseline_action": "click",
            "baseline_x": 370.3,
            "baseline_y": 240.2,
            "baseline_total_ms": 12.5,
            "baseline_proposal": "p-run-step-1-abcdef",
            "variant_label": "variant",
            "variant_action": "click",
            "variant_x": 370.3,
            "variant_y": 239.8,
            "variant_total_ms": 11.0,
            "variant_proposal": "p-run-step-1-fedcba",
            "delta_x": 0.0,
            "delta_y": -0.4,
            "timing_delta_ms": -1.5,
            "observation_hash": String(repeating: "a", count: 64),
            "config_hash": String(repeating: "b", count: 64),
            "intervention_hash": String(repeating: "c", count: 64),
            "cache_key": String(repeating: "d", count: 64),
            "cache_key_changed": true,
            "cache_hit": false,
            "baseline_unchanged": true,
            "changed_controls": ["perception.input_resolution"],
            "invalidation_reasons": ["input_hash", "config_hash", "intervention_hash"],
            "blocked_reason": NSNull(),
            "blocked_detail": NSNull(),
            "inspect_suggestion": NSNull()
        ]
        let data = try JSONSerialization.data(withJSONObject: payload)
        let preview = try JSONDecoder().decode(L3ForkPreview.self, from: data)
        XCTAssertEqual(preview.baselineLabel, "baseline")
        XCTAssertEqual(preview.variantAction, "click")
        XCTAssertEqual(preview.deltaY, -0.4)
        XCTAssertTrue(preview.cacheKeyChanged)
        XCTAssertTrue(preview.baselineUnchanged)
        XCTAssertEqual(preview.changedControls, ["perception.input_resolution"])
        XCTAssertNil(preview.blockedNotice)
        XCTAssertEqual(Set(L3ForkPreview.CodingKeys.allCases.map(\.rawValue)).count, 27)
    }

    // MARK: Validation

    func testNumericEntryValidatesBounds() {
        var model = L3CatalogModel.builtIn()
        XCTAssertFalse(model.setNumericValue(9_999, for: "perception.input_resolution"))
        XCTAssertEqual(model.value(for: "perception.input_resolution"), .int(1024))
        XCTAssertTrue(model.setNumericValue(512, for: "perception.input_resolution"))
        XCTAssertEqual(model.value(for: "perception.input_resolution"), .int(512))
        XCTAssertTrue(model.setNumericValue(0.75, for: "reasoning.temperature"))
        XCTAssertEqual(model.value(for: "reasoning.temperature"), .double(0.75))
        XCTAssertFalse(model.setValue(.bool(true), for: "perception.input_resolution"))
        XCTAssertFalse(model.setValue(.string("extreme"), for: "reasoning.effort"))
        XCTAssertFalse(model.setValue(.int(1), for: "perception.not_a_control"))
        XCTAssertTrue(model.setNumericValue(1, for: "perception.frame_history"))
    }
}
