"""Structural and mathematical verification for the M3·1 macOS capture layer.

Swift and the macOS SDK are unavailable on this Linux host, so this suite proves the
parts of M3·1 that can be checked independently:

* the required Swift modules and XCTest files exist and compose a complete seam;
* the shared geometry fixture round-trips mixed 1x/2x displays with negative origins
  in exact floating-point arithmetic, and rounding is bounded at 0.5 native px;
* the geometry-epoch sequences only advance on the documented reasons;
* ScreenCaptureKit filter construction names every registered Pip window;
* Screen Recording is user-initiated only, revocations are explicit, and no AX prompt
  API is reachable from the capture or permission modules;
* the stability snapshot wire keys cover the M0·1 Observation/DispatchIntent fields;
* patch tolerance fixtures compute exactly as the Swift primitive documents.

``swift build && swift test`` and live ScreenCaptureKit pixel checks remain
``unverified (macOS/SwiftUI excluded on linux-x64)``. These tests never capture a
screen, request a permission, or post desktop input.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from pip_core.schemas import CoordinateTransform, DispatchIntent, Observation
from pip_core.schemas.goldens import repo_root

REPO = repo_root()
CAPTURE_DIR = REPO / "app" / "PipApp" / "Capture"
SCREEN_RECORDING = REPO / "app" / "PipApp" / "Permissions" / "ScreenRecording.swift"
CAPTURE_TESTS = REPO / "app" / "Tests" / "CaptureTests"
FIXTURE = CAPTURE_TESTS / "Fixtures" / "geometry_epoch_fixtures.json"

REQUIRED_MODULES = {
    "CapturePixelBuffer.swift",
    "RetinaCoordinateTransform.swift",
    "ScreenCapturePipeline.swift",
    "SensitiveRegionMasker.swift",
    "StabilitySnapshot.swift",
}

REQUIRED_TEST_FILES = {
    "CaptureTestSupport.swift",
    "RetinaTransformTests.swift",
    "CapturePipelineTests.swift",
    "SensitiveMaskingTests.swift",
    "PatchComparisonTests.swift",
    "ScreenRecordingPermissionTests.swift",
}

REQUIRED_SWIFT_TESTS = {
    "testCoordinateSpacesNameEveryOriginAndUnit",
    "testMixedScaleMultiDisplayRoundTripsHaveZeroNativePixelError",
    "testNegativeOriginExternalDisplaysLeftAndAbove",
    "testWindowOffsetsCropAndModelResizeRoundTrip",
    "testRoundingErrorIsBoundedAtHalfANativePixel",
    "testGeometryEpochAdvancesOnTopologyScaleWindowAndSpaceChanges",
    "testGeometryEpochChangeInvalidatesProposalsAndApprovals",
    "testSchemaCoordinateRecordUsesM01WireKeys",
    "testFixtureCoversEveryGeometryChangeReason",
    "testScreenCaptureKitExclusionPlanCoversEveryRegisteredPipWindow",
    "testPipelineExcludesAllRegisteredPipWindowsFromShareableContent",
    "testPipelineRejectsBlankStaleUnauthorizedAndEpochMismatchedCaptures",
    "testScopedPipOverlayWindowIsRejected",
    "testRevokingScreenRecordingMidRunHaltsCaptureWithoutCrashing",
    "testCaptureRejectsImageThatIsNotNativeResolution",
    "testPixelExclusionAuditDetectsSentinelPixels",
    "testPixelExclusionAuditReportsVacuousAuditHonestly",
    "testSharingTypeAloneIsNotCaptureExclusionProof",
    "testPatchCaptureReturnsBoundedStabilitySnapshot",
    "testFrameStatisticsRejectAUniformBlankImage",
    "testRGBAImageRoundTripPreservesTopLeftRows",
    "testSystemGeometryProviderRejectsMalformedDisplayIds",
    "testPatchRequestRejectsUnboundedPatchBeforeCapture",
    "testUserExcludedRegionsAreMaskedBeforePixelsLeaveCapture",
    "testAXDisabledSecureInputPausesWithoutRequestingAccessibility",
    "testAXAuthorizedSecureTextFieldIsMasked",
    "testAXAuthorizedSecureInputWithoutLocatableFieldPauses",
    "testAXDisabledWithoutSecureInputMarksDegradedDetection",
    "testFractionalMaskRegionsAreRoundedOutwardToWholePixels",
    "testMaskedPixelsAreOpaqueBlackAndMetadataNamesEveryRegion",
    "testSecureTextFieldRoleIsAXSecureTextField",
    "testInvalidCaptureGeometryPausesInsteadOfReturningPixels",
    "testPatchTolerancesMatchSharedFixtures",
    "testIdenticalPatchIsWithinTolerance",
    "testStructuralDriftExceedsTolerance",
    "testStaleOrEpochMismatchedPatchIsOutsideTolerance",
    "testPatchDimensionMismatchIsOutsideTolerance",
    "testStabilitySnapshotWireKeysMatchM01Contracts",
    "testStabilitySnapshotCarriesBoundedPatchPixelsAndLumaMean",
    "testLumaMeanUsesRec709Weights",
    "testPermissionIsRequestedOnlyWhenUserInitiatedAndNotDetermined",
    "testUserInitiatedRequestCanGrantAccess",
    "testDeniedPermissionIsNeverRequestedAgain",
    "testRevokingScreenRecordingMidRunHaltsAndGuidesRecovery",
    "testNoteMidRunRevocationIsIdempotent",
    "testDeniedPermissionKeepsSyntheticAndOfflineFallbacksAvailable",
    "testScopeIndicatorTracksLiveCaptureScope",
    "testRefreshAdoptsAGrantMadeInSystemSettingsWithoutPrompting",
    "testUnavailablePlatformReportsUnavailableWithoutRequesting",
}

GEOMETRY_REASONS = {
    "display_topology",
    "backing_scale",
    "window_topology",
    "window_move",
    "window_resize",
    "space_switch",
}

SNAPSHOT_PROPERTIES = {
    "observationHash",
    "capturedAtMonotonicMs",
    "maxFrameAgeMs",
    "geometryEpoch",
    "displayId",
    "frontmostAppBundleId",
    "frontmostWindowId",
    "focusState",
    "targetPatchRect",
    "targetPatchHash",
    "targetPatchLumaMean",
    "patchPixels",
}

SNAPSHOT_WIRE_KEYS = {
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
    "patch_pixels",
}

PATCH_RESULT_WIRE_KEYS = {
    "normalized_mad",
    "max_channel_delta",
    "structural_drift",
    "geometry_epoch_matched",
    "frame_age_ms",
    "within_tolerance",
}


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required file {path}"
    return path.read_text(encoding="utf-8")


def _extract_block(source: str, open_brace: int) -> str:
    depth = 0
    for index in range(open_brace, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return source[open_brace + 1 : index]
    raise AssertionError("unbalanced braces in Swift source")


def _struct_body(source: str, name: str) -> str:
    match = re.search(rf"public struct {name}\b[^{{]*\{{", source)
    assert match is not None, f"missing Swift struct {name}"
    return _extract_block(source, match.end() - 1)


def _enum_cases(source: str, name: str) -> dict[str, str]:
    match = re.search(rf"public enum {name}:[^{{]*\{{", source)
    assert match is not None, f"missing Swift enum {name}"
    body = _extract_block(source, match.end() - 1)
    cases: dict[str, str] = {}
    for line in body.splitlines():
        case_match = re.match(r"\s*case (\w+)(?: = \"([^\"]+)\")?\s*$", line)
        if case_match is None:
            continue
        cases[case_match.group(1)] = case_match.group(2) or case_match.group(1)
    assert cases, f"Swift enum {name} declares no cases"
    return cases


def _stored_properties(source: str, struct_name: str) -> set[str]:
    body = _struct_body(source, struct_name)
    head = body.split("enum CodingKeys", 1)[0]
    properties = set(re.findall(r"public let (\w+):", head))
    assert properties, f"{struct_name} declares no public stored properties"
    return properties


def _coding_keys(source: str, struct_name: str) -> dict[str, str]:
    body = _struct_body(source, struct_name)
    coding_index = body.find("enum CodingKeys")
    assert coding_index >= 0, f"{struct_name} has no CodingKeys"
    block = _extract_block(body, body.find("{", coding_index))
    keys: dict[str, str] = {}
    for line in block.splitlines():
        case_match = re.match(r"\s*case (.+?)\s*$", line)
        if case_match is None:
            continue
        declaration = case_match.group(1)
        if ' = "' in declaration:
            swift_name, _, raw_value = declaration.partition(' = "')
            keys[swift_name.strip()] = raw_value.rstrip('"')
        else:
            for swift_name in declaration.split(","):
                keys[swift_name.strip()] = swift_name.strip()
    assert keys, f"{struct_name} CodingKeys is empty"
    return keys


def _capture_sources() -> str:
    chunks = [_read(path) for path in sorted(CAPTURE_DIR.glob("*.swift"))]
    assert chunks, "no M3·1 capture sources found"
    return "\n".join(chunks)


def _test_sources() -> str:
    chunks = [_read(path) for path in sorted(CAPTURE_TESTS.glob("*.swift"))]
    assert chunks, "no M3·1 Swift test sources found"
    return "\n".join(chunks)


def _fixture() -> dict[str, Any]:
    assert FIXTURE.is_file(), f"missing shared fixture {FIXTURE}"
    return json.loads(_read(FIXTURE))


def _display_map(fixture: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {display["display_id"]: display for display in fixture["displays"]}


def _round_half_away_from_zero(value: float) -> float:
    return math.copysign(math.floor(abs(value) + 0.5), value)


def _signature_changes(
    previous: dict[str, Any] | None,
    current: dict[str, Any],
) -> list[str]:
    """Independent Python copy of the documented Swift detector rules."""

    if previous is None:
        return []
    reasons: list[str] = []

    old_displays = {display["display_id"]: display for display in previous["displays"]}
    new_displays = {display["display_id"]: display for display in current["displays"]}
    topology_changed = set(old_displays) != set(new_displays)
    if not topology_changed:
        topology_changed = any(
            old["native_width_px"] != new_displays[display_id]["native_width_px"]
            or old["native_height_px"] != new_displays[display_id]["native_height_px"]
            or old["origin_x"] != new_displays[display_id]["origin_x"]
            or old["origin_y"] != new_displays[display_id]["origin_y"]
            for display_id, old in old_displays.items()
        )
    if topology_changed:
        reasons.append("display_topology")

    if any(
        old["backing_scale"] != new_displays[display_id]["backing_scale"]
        for display_id, old in old_displays.items()
        if display_id in new_displays
    ):
        reasons.append("backing_scale")

    old_windows = {window["window_id"]: window for window in previous["windows"]}
    new_windows = {window["window_id"]: window for window in current["windows"]}
    if set(old_windows) != set(new_windows):
        reasons.append("window_topology")
    moved = False
    resized = False
    for window_id, old in old_windows.items():
        new = new_windows.get(window_id)
        if new is None:
            continue
        if (
            old["display_id"] != new["display_id"]
            or old["origin_x"] != new["origin_x"]
            or old["origin_y"] != new["origin_y"]
        ):
            moved = True
        if old["width"] != new["width"] or old["height"] != new["height"]:
            resized = True
    if moved:
        reasons.append("window_move")
    if resized:
        reasons.append("window_resize")
    if previous["active_space_id"] != current["active_space_id"]:
        reasons.append("space_switch")
    return reasons


def _patch_metrics(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    tolerance: dict[str, Any],
    frame_age_ms: int,
    geometry_epoch_matched: bool,
) -> dict[str, float | int | bool]:
    width = reference["width"]
    height = reference["height"]
    pixel_count = width * height
    total_delta = 0
    maximum = 0
    changed = 0
    luma_total = 0.0
    for index in range(pixel_count):
        offset = index * 4
        pixel_maximum = 0
        for channel in range(3):
            delta = abs(
                reference["rgba"][offset + channel]
                - candidate["rgba"][offset + channel]
            )
            total_delta += delta
            pixel_maximum = max(pixel_maximum, delta)
        maximum = max(maximum, pixel_maximum)
        if pixel_maximum > tolerance["structural_pixel_delta_threshold"]:
            changed += 1
        red, green, blue = candidate["rgba"][offset : offset + 3]
        luma_total += 0.2126 * red + 0.7152 * green + 0.0722 * blue
    normalized_mad = total_delta / (pixel_count * 3 * 255)
    structural_drift = changed / pixel_count
    within = (
        frame_age_ms <= tolerance["max_frame_age_ms"]
        and (not tolerance["require_geometry_epoch_match"] or geometry_epoch_matched)
        and normalized_mad <= tolerance["normalized_mad_ceiling"]
        and maximum <= tolerance["max_channel_delta_ceiling"]
        and structural_drift <= tolerance["structural_drift_ceiling"]
    )
    return {
        "normalized_mad": normalized_mad,
        "max_channel_delta": maximum,
        "structural_drift": structural_drift,
        "luma_mean": luma_total / pixel_count,
        "within_tolerance": within,
    }


def test_required_capture_modules_and_swift_tests_exist() -> None:
    for name in sorted(REQUIRED_MODULES):
        assert (CAPTURE_DIR / name).is_file(), f"missing M3·1 module {name}"
    assert SCREEN_RECORDING.is_file(), "missing ScreenRecording.swift"
    for name in sorted(REQUIRED_TEST_FILES):
        assert (CAPTURE_TESTS / name).is_file(), f"missing M3·1 test file {name}"
    assert FIXTURE.is_file(), "missing shared geometry-epoch fixture"

    tests = _test_sources()
    for name in REQUIRED_TEST_FILES:
        if name == "CaptureTestSupport.swift":
            continue
        source = _read(CAPTURE_TESTS / name)
        assert "import XCTest" in source, f"{name} is not an XCTest file"
        assert "@testable import PipShell" in source, f"{name} does not test PipShell"
    assert "#filePath" in tests, "Swift tests must resolve the fixture via #filePath"
    assert "geometry_epoch_fixtures.json" in tests
    test_count = len(re.findall(r"func test\w+\(", tests))
    assert test_count >= 40, f"expected at least 40 capture tests, found {test_count}"

    missing = sorted(name for name in REQUIRED_SWIFT_TESTS if name not in tests)
    assert not missing, f"missing required Swift acceptance tests: {missing}"


def test_coordinate_spaces_rounding_and_epoch_contract_are_explicit() -> None:
    source = _read(CAPTURE_DIR / "RetinaCoordinateTransform.swift")
    spaces = _enum_cases(source, "RetinaCoordinateSpace")
    assert set(spaces.values()) == {
        "model_px",
        "native_px",
        "window_local_pt",
        "cg_display_global_pt",
    }
    assert "maximumErrorPx: CGFloat = 0.5" in source
    assert ".toNearestOrAwayFromZero" in source
    assert "func nativeToGlobal" in source
    assert "func globalToNative" in source
    assert "func modelToNative" in source
    assert "func nativeToModel" in source
    assert "func windowLocalToNative" in source
    assert "func nativeToWindowLocal" in source

    reasons = _enum_cases(source, "GeometryChangeReason")
    assert set(reasons.values()) == GEOMETRY_REASONS
    assert "public func record(_ next: CaptureGeometrySignature)" in source
    assert "epoch = epoch.advanced()" in source
    assert "func invalidates(proposal: GeometryBoundProposal)" in source
    assert "func invalidates(approval: GeometryBoundApproval)" in source
    assert "CaptureGeometryChangeDetector" in source
    coordinate_keys = _coding_keys(source, "PipCaptureCoordinateRecord")
    assert set(coordinate_keys.values()) == set(CoordinateTransform.model_fields)


def test_fixture_transform_math_has_zero_native_pixel_error() -> None:
    fixture = _fixture()
    displays = _display_map(fixture)
    scales: set[float] = set()
    negative_x = False
    negative_y = False
    for display in displays.values():
        if display["origin_x"] < 0:
            negative_x = True
        if display["origin_y"] < 0:
            negative_y = True

    for case in fixture["coordinate_cases"]:
        display = displays[case["display_id"]]
        scale = display["backing_scale"]
        scales.add(scale)
        window = case["window"]
        if window is not None:
            assert window["display_id"] == display["display_id"]
            origin_x = window["origin_x"]
            origin_y = window["origin_y"]
            full_width = window["width"] * scale
            full_height = window["height"] * scale
        else:
            origin_x = display["origin_x"]
            origin_y = display["origin_y"]
            full_width = display["native_width_px"]
            full_height = display["native_height_px"]

        crop = case["crop"]
        crop_x = crop["origin_x_native_px"]
        crop_y = crop["origin_y_native_px"]
        crop_width = crop["width_native_px"]
        crop_height = crop["height_native_px"]
        assert crop_x >= 0 and crop_y >= 0
        assert crop_x + crop_width <= full_width
        assert crop_y + crop_height <= full_height

        model = case["model"]
        resize_x = model["width_px"] / crop_width
        resize_y = model["height_px"] / crop_height
        assert resize_x > 0 and resize_y > 0

        for point in case["points"]:
            global_x = origin_x + point["native_x"] / scale
            global_y = origin_y + point["native_y"] / scale
            assert global_x == point["global_x"], (case["case_id"], point)
            assert global_y == point["global_y"], (case["case_id"], point)
            assert (point["global_x"] - origin_x) * scale == point["native_x"]
            assert (point["global_y"] - origin_y) * scale == point["native_y"]

            native_x = crop_x + point["model_x"] / resize_x
            native_y = crop_y + point["model_y"] / resize_y
            assert native_x == point["native_x"], (case["case_id"], point)
            assert native_y == point["native_y"], (case["case_id"], point)
            assert (point["native_x"] - crop_x) * resize_x == point["model_x"]
            assert (point["native_y"] - crop_y) * resize_y == point["model_y"]

            if window is not None:
                assert point["native_x"] / scale == point["window_local_x"]
                assert point["native_y"] / scale == point["window_local_y"]
                assert point["window_local_x"] * scale == point["native_x"]
                assert point["window_local_y"] * scale == point["native_y"]
            else:
                assert point["window_local_x"] is None
                assert point["window_local_y"] is None

    assert scales == {1.0, 2.0}
    assert negative_x and negative_y, "fixture must cover negative display origins"


def test_rounding_is_half_away_from_zero_and_bounded() -> None:
    fixture = _fixture()
    policy = fixture["rounding_policy"]
    assert policy["mode"] == "to_nearest_away_from_zero"
    assert policy["maximum_error_native_px"] == 0.5
    ties = 0
    for case in policy["cases"]:
        rounded = _round_half_away_from_zero(case["value"])
        assert rounded == case["rounded"], case
        error = abs(rounded - case["value"])
        assert error <= policy["maximum_error_native_px"]
        assert math.isclose(error, case["error"], abs_tol=1e-12)
        if abs(abs(case["value"]) % 1 - 0.5) < 1e-12:
            ties += 1
    assert ties >= 2, "rounding policy must document half-way ties"

    for coordinate_case in fixture["coordinate_cases"]:
        for target in coordinate_case["rounding_targets"]:
            rounded_x = _round_half_away_from_zero(target["native_x"])
            rounded_y = _round_half_away_from_zero(target["native_y"])
            assert rounded_x == target["rounded_x"]
            assert rounded_y == target["rounded_y"]
            assert abs(rounded_x - target["native_x"]) <= 0.5
            assert abs(rounded_y - target["native_y"]) <= 0.5

    source = _read(CAPTURE_DIR / "RetinaCoordinateTransform.swift")
    assert "maximumErrorPx: CGFloat = 0.5" in source
    assert "maximumErrorPx = 1" not in source


def test_epoch_sequences_match_detector_rules() -> None:
    fixture = _fixture()
    sequences = fixture["epoch_sequences"]
    assert len(sequences) >= 3
    observed_reasons: set[str] = set()

    for sequence in sequences:
        epoch = sequence["initial_epoch"]
        previous: dict[str, Any] | None = None
        for step in sequence["steps"]:
            state = step["state"]
            reasons = _signature_changes(previous, state)
            assert reasons == step["changes"], (
                sequence["sequence_id"],
                reasons,
                step["changes"],
            )
            if reasons:
                epoch += 1
            assert epoch == step["expected_epoch"], sequence["sequence_id"]
            observed_reasons.update(reasons)
            previous = state

    assert observed_reasons == GEOMETRY_REASONS
    assert any(
        "display_topology" in step["changes"] and not step["changes"][1:]
        for sequence in sequences
        for step in sequence["steps"]
    ), "fixture must cover a pure display reconnect"


def test_screencapturekit_pipeline_excludes_every_registered_window() -> None:
    source = _read(CAPTURE_DIR / "ScreenCapturePipeline.swift")
    assert "import ScreenCaptureKit" in source
    assert "SCShareableContent.excludingDesktopWindows" in source
    assert "SCContentFilter(" in source
    assert "excludingApplications: []" in source
    assert "exceptingWindows: resolved.windows" in source
    assert "SCContentFilter(desktopIndependentWindow: scWindow)" in source
    assert "SCScreenshotManager.captureImage(" in source
    assert "SCStreamConfiguration()" in source
    assert "configuration.showsCursor = false" in source
    assert "configuration.scalesToFit = false" in source
    assert "configuration.width = Int(NativePixelRounding.round(cropNativePx.width))" in source
    assert "configuration.height = Int(NativePixelRounding.round(cropNativePx.height))" in source
    assert "cropNativePx.minX / display.backingScale" in source
    assert "cropNativePx.minY / display.backingScale" in source
    assert "sharingType" in source
    assert "not proof" in source.lower()
    assert ".sharingType =" not in source, "capture must not set sharingType as proof"

    assert "PipCaptureExclusionPlan" in source
    assert "filterExcludedWindowNumbers" in source
    assert "absentFromShareableContentWindowNumbers" in source
    assert "PipPixelExclusionAudit" in source
    assert "PipExclusionSentinel" in source
    assert "disposableNativeMagenta" in source
    assert "frame.capturePixelRect(forGlobalRect:" in source
    assert "raster.pixel(x: x, y: y)" in source
    assert "vacuous" in source

    for error_case in (
        "case unauthorized",
        "case permissionRevokedMidRun",
        "case blankFrame",
        "case staleFrame",
        "case geometryEpochMismatch",
        "case exclusionIncomplete",
        "case scopedWindowIsPipOverlay",
        "case unexpectedImageSize",
        "case sensitiveContentUnprotected",
    ):
        assert error_case in source, f"missing typed capture error {error_case}"

    assert "case .activeDisplay, .display:" in _read(
        CAPTURE_DIR / "ScreenCapturePipeline.swift"
    ) or "case .activeDisplay" in source
    assert "PipCaptureValidator.validate" in source
    assert "statistics.isBlank" in source
    assert "ageMs > input.maxFrameAgeMs" in source
    assert "frameGeometryEpoch != input.expectedGeometryEpoch" in source
    assert "excludedWindowNumbers.contains(windowNumber)" in source


def test_screen_recording_is_explicit_and_never_prompts_ax() -> None:
    source = _read(SCREEN_RECORDING)
    statuses = _enum_cases(source, "ScreenRecordingStatus")
    assert set(statuses.values()) == {
        "not_determined",
        "authorized",
        "denied",
        "revoked_mid_run",
        "unavailable",
    }
    assert "func requestIfNeeded(userInitiated: Bool)" in source
    assert "CGPreflightScreenCaptureAccess" in source
    assert source.count("CGRequestScreenCaptureAccess") == 1
    assert "let shouldRequest = userInitiated" in source
    assert "currentStatus == .notDetermined" in source
    assert "!requestedAuthorization" in source
    assert "func noteMidRunRevocation" in source
    assert "revokedMidRun" in source
    assert "onCaptureHalted" in source
    assert "ScreenRecordingHalt" in source
    assert "ScreenRecordingRecoveryGuidance" in source
    assert "settingsURLString" in source
    assert "syntheticWorldsAvailable: true" in source
    assert "offlineSideToolsAvailable: true" in source
    assert "ScreenRecordingScopeIndicator" in source
    assert "never requests Accessibility" in source

    all_sources = _capture_sources() + "\n" + source
    for prompting_api in (
        "AXIsProcessTrustedWithOptions",
        "kAXTrustedCheckOptionPrompt",
        "AXIsProcessTrusted(",
    ):
        assert prompting_api not in all_sources, (
            f"capture or permission code must not request AX ({prompting_api})"
        )
    for crash in ("fatalError(", "preconditionFailure("):
        assert crash not in all_sources, f"capture path must not crash on revocation: {crash}"


def test_ax_disabled_secure_input_pauses_without_requesting_ax() -> None:
    source = _read(CAPTURE_DIR / "SensitiveRegionMasker.swift")
    assert "IsSecureEventInputEnabled()" in source
    assert "import Carbon" in source
    assert "AXSecureTextField" in source
    assert "SensitiveMaskPauseCode" in source
    assert "secureInputWithoutLocatableField" in source
    assert "pauseCapture" in source
    assert "degradedSecureFieldDetection" in source
    assert "public static func decide(_ request: SensitiveMaskRequest)" in source
    assert "PipAXSecureTextFieldLocator" in source
    assert "AXUIElementCopyAttributeValue" in source
    assert "maskVersion = \"mask-v1\"" in source
    assert "maskPixel = PipRGBAPixel.opaqueBlack" in source
    assert "before captured pixels leave" in source
    assert "raster.fill(rect:" in source
    assert "maskedPixelCount" in source
    assert "maskPlanHash" in source
    assert "maskedRegions" in source
    assert "never requests Accessibility implicitly" in source
    assert "guard request.accessibility.isAuthorized else" in source
    assert "no AXSecureTextField was found inside this capture" in source


def test_stability_snapshot_matches_m01_contract_fields() -> None:
    source = _read(CAPTURE_DIR / "StabilitySnapshot.swift")
    assert "import PipSchema" in source
    assert _stored_properties(source, "CaptureStabilitySnapshot") == SNAPSHOT_PROPERTIES
    keys = _coding_keys(source, "CaptureStabilitySnapshot")
    assert set(keys) == SNAPSHOT_PROPERTIES
    assert set(keys.values()) == SNAPSHOT_WIRE_KEYS
    assert "focusState: FocusState" in source
    assert "public let patchPixels: PatchPixelBuffer" in source
    assert "public let targetPatchLumaMean: Double" in source
    assert "public let geometryEpoch: Int" in source

    observation_fields = set(Observation.model_fields)
    intent_fields = set(DispatchIntent.model_fields)
    assert {"captured_at_monotonic_ms", "geometry_epoch", "mask_version"} <= observation_fields
    assert {"observation_hash", "geometry_epoch", "focus_state"} <= intent_fields
    assert {
        "observation_hash",
        "captured_at_monotonic_ms",
        "geometry_epoch",
        "focus_state",
    } <= SNAPSHOT_WIRE_KEYS

    result_properties = _stored_properties(source, "PatchComparisonResult")
    assert {
        "normalizedMAD",
        "maxChannelDelta",
        "structuralDrift",
        "geometryEpochMatched",
        "frameAgeMs",
        "withinTolerance",
    } <= result_properties
    result_keys = _coding_keys(source, "PatchComparisonResult")
    assert set(result_keys.values()) >= PATCH_RESULT_WIRE_KEYS
    assert "PatchComparisonPrimitive" in source
    assert "M3·2 owns" in source
    assert "func shouldAbort" not in source
    assert "abortDispatch" not in source
    assert "CaptureTiming" in source
    assert "stability patch exceeds the" in source
    assert "defaultMaxFrameAgeMs = 500" in source
    assert "maximumFrameAgeMs = 60_000" in source
    assert "maximumPixels = 256 * 256" in source


def test_patch_tolerance_fixtures_compute_exactly() -> None:
    fixture = _fixture()
    source = _read(CAPTURE_DIR / "StabilitySnapshot.swift")
    patch = fixture["patch_tolerance"]
    default = patch["default"]
    assert default["normalized_mad_ceiling"] == 0.01
    assert default["max_channel_delta_ceiling"] == 8
    assert default["structural_drift_ceiling"] == 0.002
    assert default["structural_pixel_delta_threshold"] == 24
    assert default["max_frame_age_ms"] == 500
    assert default["require_geometry_epoch_match"] is True

    for token in (
        "normalizedMADCoeiling: 0.01",
        "maxChannelDeltaCeiling: 8",
        "structuralDriftCeiling: 0.002",
        "structuralPixelDeltaThreshold: 24",
        "maxFrameAgeMs: CaptureTiming.defaultMaxFrameAgeMs",
        "requireGeometryEpochMatch: true",
        "pixelMaximum > tolerance.structuralPixelDeltaThreshold",
        "Double(pixelCount) * 3.0 * 255.0",
        "max(0, nowMonotonicMs - candidate.capturedAtMonotonicMs)",
        "reference.geometryEpoch == candidate.geometryEpoch",
    ):
        assert token in source, f"patch primitive omits {token}"

    assert len(patch["cases"]) >= 6
    for case in patch["cases"]:
        reference = case["reference"]
        candidate = case["candidate"]
        assert reference["width"] * reference["height"] * 4 == len(reference["rgba"])
        assert candidate["width"] * candidate["height"] * 4 == len(candidate["rgba"])
        assert all(0 <= value <= 255 for value in reference["rgba"])
        assert all(0 <= value <= 255 for value in candidate["rgba"])
        metrics = _patch_metrics(
            reference,
            candidate,
            default,
            case["frame_age_ms"],
            case["geometry_epoch_matched"],
        )
        expected = case["expected"]
        assert math.isclose(
            metrics["normalized_mad"], expected["normalized_mad"], abs_tol=1e-12
        )
        assert metrics["max_channel_delta"] == expected["max_channel_delta"]
        assert math.isclose(
            metrics["structural_drift"], expected["structural_drift"], abs_tol=1e-12
        )
        assert math.isclose(metrics["luma_mean"], expected["luma_mean"], abs_tol=1e-9)
        assert metrics["within_tolerance"] is expected["within_tolerance"]


def test_swift_tests_cover_capture_acceptance_behaviours() -> None:
    tests = _test_sources()
    for behaviour in (
        "PipCaptureValidator.validate",
        "PipPixelExclusionAudit.audit",
        "SensitiveMaskPolicy.decide",
        "SensitiveRegionMasker.apply",
        "PatchComparisonPrimitive.compare",
        "StabilitySnapshotBuilder.snapshot",
        "ScreenRecordingPermissionController",
        "GeometryEpochTracker",
        "PipCaptureExclusionPlan.make",
        "captureStabilitySnapshot",
        "PipSystemCaptureGeometryProvider",
    ):
        assert behaviour in tests, f"Swift tests do not exercise {behaviour}"
    assert "Tests/PipSchemaTests" not in tests
    assert "GoldenCatalog.verify" not in tests


def test_geometry_fixture_is_deterministic_and_complete() -> None:
    fixture = _fixture()
    assert fixture["fixture_version"] == "1.0"
    assert fixture["owner"] == "M3·1"
    assert len(fixture["displays"]) == 3
    display_ids = [display["display_id"] for display in fixture["displays"]]
    assert len(display_ids) == len(set(display_ids))
    assert len(fixture["coordinate_cases"]) == 4
    case_ids = [case["case_id"] for case in fixture["coordinate_cases"]]
    assert len(case_ids) == len(set(case_ids))
    assert any(case["window"] is None for case in fixture["coordinate_cases"])
    assert any(case["window"] is not None for case in fixture["coordinate_cases"])
    sequence_ids = [sequence["sequence_id"] for sequence in fixture["epoch_sequences"]]
    assert len(sequence_ids) == len(set(sequence_ids))
    patch_case_ids = [case["case_id"] for case in fixture["patch_tolerance"]["cases"]]
    assert len(patch_case_ids) == len(set(patch_case_ids))
