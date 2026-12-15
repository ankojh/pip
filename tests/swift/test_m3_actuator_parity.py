"""Structural, protocol and privacy checks for the M3·2 native Swift layer.

Swift and the macOS SDK are unavailable on this Linux host, so ``swift build &&
swift test`` cannot run here. This suite proves the statically checkable invariants
of the M3·2 actuator, pre-dispatch gate, permissions and hardware-priority
Stop/Take Over code:

* every required source/test file exists and names the expected entry points;
* every frozen ``ActionType`` is handled explicitly by the native actuator;
* the pre-dispatch gate delegates to native canonical hash recomputation and
  rechecks every ``ApprovalGrant`` binding, expiry, non-screen origin and
  single-use dispatch identity;
* the listen-only takeover tap handles both disabled-tap notifications, gates
  re-enable behind live permission/scope checks and retains no key identity;
* the atomic cutoff latch cannot wait on Python/sockets/UI, and telemetry reports
  the two intervals separately with raw counts and the declared 100 ms gate;
* executor mode rules withhold actuator handles from observe/predict/L4;
* permission status never triggers a prompt and capability advertisement fails
  closed when Input Monitoring or tap health is missing;
* canonical target/payload hashing matches the engine's Python hashes for invented
  fixtures (the arithmetic is reproduced here independently).

Behavioural Swift coverage lives in ``app/Tests/ActuatorTests`` and
``app/Tests/NativeIntegrationTests`` and remains unverified until run with
``swift test`` on macOS 14+. Nothing here captures a screen, grants a permission or
posts any desktop input.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from pip_core.schemas import ActionType
from pip_core.schemas.goldens import repo_root

APP_ROOT = repo_root() / "app"
PIPAPP_ROOT = APP_ROOT / "PipApp"
ACTUATOR_ROOT = PIPAPP_ROOT / "Actuator"
SAFETY_ROOT = PIPAPP_ROOT / "Safety"
PERMISSIONS_ROOT = PIPAPP_ROOT / "Permissions"
ACTUATOR_TESTS = APP_ROOT / "Tests" / "ActuatorTests"
NATIVE_INTEGRATION_TESTS = APP_ROOT / "Tests" / "NativeIntegrationTests"

REQUIRED_SOURCES = {
    "Actuator/ActuatorTypes.swift": ACTUATOR_ROOT / "ActuatorTypes.swift",
    "Actuator/ExecutionModeGuard.swift": ACTUATOR_ROOT / "ExecutionModeGuard.swift",
    "Actuator/CanonicalProposalHash.swift": ACTUATOR_ROOT / "CanonicalProposalHash.swift",
    "Actuator/ApprovalGrantRecheck.swift": ACTUATOR_ROOT / "ApprovalGrantRecheck.swift",
    "Actuator/StabilityCheck.swift": ACTUATOR_ROOT / "StabilityCheck.swift",
    "Actuator/PreDispatchGate.swift": ACTUATOR_ROOT / "PreDispatchGate.swift",
    "Actuator/HIDEventSink.swift": ACTUATOR_ROOT / "HIDEventSink.swift",
    "Actuator/HIDActuator.swift": ACTUATOR_ROOT / "HIDActuator.swift",
    "Actuator/KeyChord.swift": ACTUATOR_ROOT / "KeyChord.swift",
    "Actuator/SecureFieldGuard.swift": ACTUATOR_ROOT / "SecureFieldGuard.swift",
    "Actuator/ClipboardCoordinator.swift": ACTUATOR_ROOT / "ClipboardCoordinator.swift",
    "Safety/NativeSafetyController.swift": SAFETY_ROOT / "NativeSafetyController.swift",
    "Safety/TakeoverEventTap.swift": SAFETY_ROOT / "TakeoverEventTap.swift",
    "Safety/ModifierAndButtonTracker.swift": SAFETY_ROOT / "ModifierAndButtonTracker.swift",
    "Safety/CutoffLatencyTelemetry.swift": SAFETY_ROOT / "CutoffLatencyTelemetry.swift",
    "Safety/SafetyHealthLog.swift": SAFETY_ROOT / "SafetyHealthLog.swift",
    "Safety/EmergencyChord.swift": SAFETY_ROOT / "EmergencyChord.swift",
    "Safety/FocusTakeoverMonitor.swift": SAFETY_ROOT / "FocusTakeoverMonitor.swift",
    "Permissions/Accessibility.swift": PERMISSIONS_ROOT / "Accessibility.swift",
    "Permissions/InputMonitoring.swift": PERMISSIONS_ROOT / "InputMonitoring.swift",
    "Permissions/PermissionRegistry.swift": PERMISSIONS_ROOT / "PermissionRegistry.swift",
}

REQUIRED_ACTUATOR_TESTS = {
    "TestSupport.swift",
    "ExecutionModeGuardTests.swift",
    "NativeSafetyControllerTests.swift",
    "ModifierAndButtonTrackerTests.swift",
    "TakeoverEventTapTests.swift",
    "PreDispatchGateTests.swift",
    "HIDActuatorTests.swift",
    "CutoffLatencyTelemetryTests.swift",
    "PermissionRegistryTests.swift",
    "CanonicalProposalHashTests.swift",
}

REQUIRED_NATIVE_INTEGRATION_TESTS = {
    "NativeIntegrationHarness.swift",
    "M3NativeIntegrationTests.swift",
}

ACTION_SWIFT_CASES = {
    "click": "click",
    "double_click": "doubleClick",
    "right_click": "rightClick",
    "move": "move",
    "drag": "drag",
    "scroll": "scroll",
    "type_text": "typeText",
    "key_press": "keyPress",
    "hotkey": "hotkey",
    "wait": "wait",
    "finish": "finish",
    "abort": "abort",
}


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required file {path}"
    return path.read_text(encoding="utf-8")


def _strip_comments_and_strings(source: str) -> str:
    """Remove // comments, /* */ comments and string literals for structural scans."""
    without_block = re.sub(r"/\*.*?\*/", " ", source, flags=re.DOTALL)
    without_line = re.sub(r"//[^\n]*", " ", without_block)
    return re.sub(r'"(?:\\.|[^"\\])*"', '""', without_line)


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


def _struct_block(source: str, name: str) -> str:
    match = re.search(rf"(?:public |private |internal )?struct {name}\b[^{{]*\{{", source)
    assert match is not None, f"missing struct {name}"
    return _extract_block(source, match.end() - 1)


def _struct_properties(source: str, name: str) -> set[str]:
    block = _struct_block(source, name)
    return {
        match.group(1)
        for match in re.finditer(r"public let (\w+):", block)
    }


def _function_body(source: str, signature_fragment: str) -> str:
    index = source.find(signature_fragment)
    assert index >= 0, f"missing function signature {signature_fragment!r}"
    brace = source.find("{", index)
    assert brace >= 0, f"missing body for {signature_fragment!r}"
    return _extract_block(source, brace)


def _assert_file_set(directory: Path, expected: set[str], label: str) -> None:
    assert directory.is_dir(), f"missing {label} directory {directory}"
    present = {path.name for path in directory.glob("*.swift")}
    missing = sorted(expected - present)
    assert not missing, f"missing {label} files: {missing}"


# MARK: - Files and tests


def test_required_actuator_safety_and_permission_sources_exist() -> None:
    for label, path in REQUIRED_SOURCES.items():
        assert path.is_file(), f"missing M3·2 source {label}"
        assert path.stat().st_size > 200, f"{label} is unexpectedly empty"
    _assert_file_set(ACTUATOR_TESTS, REQUIRED_ACTUATOR_TESTS, "ActuatorTests")
    _assert_file_set(
        NATIVE_INTEGRATION_TESTS,
        REQUIRED_NATIVE_INTEGRATION_TESTS,
        "NativeIntegrationTests",
    )


def test_required_actuator_tests_cover_every_named_fault() -> None:
    all_tests = "\n".join(
        _read(ACTUATOR_TESTS / name) for name in sorted(REQUIRED_ACTUATOR_TESTS)
    )
    required_functions = {
        "testPredictAndL4NeverReceiveAnActuatorHandle",
        "testPostGrantTargetMutationIsRejectedByTheNativeHashRecheck",
        "testPostGrantPayloadMutationIsRejectedByTheNativeHashRecheck",
        "testPostGrantDisplayedFingerprintMutationIsRejected",
        "testStopMidDragSuppressesRemainingMovesAndReleasesTheButton",
        "testEveryHeldModifierIsReleasedExactlyOnce",
        "testTapDisabledByTimeoutInhibitsAndAttemptsAuthorizedRecovery",
        "testTapDisabledByUserInputIsAlsoHandled",
        "testIntentionalPermissionRevocationIsNeverOverridden",
        "testWatchdogDetectsAWedgeTapDuringAnActiveRun",
        "testUnicodeTypingNeverRetainsTheTypedText",
        "testSecureFieldRefusesTypingBeforeAnyEvent",
        "testAHungConsumerCannotDelayTheInhibitOrCleanupInterval",
        "testDuplicateDispatchIdIsRejectedAndNeverReplayed",
        "testLostAcknowledgementLeavesAnUnresolvedRecordAndIsNotRetried",
    }
    for name in sorted(required_functions):
        assert f"func {name}(" in all_tests, f"ActuatorTests is missing {name}"


def test_native_integration_scaffolding_covers_flood_stall_reconnect_and_latency() -> None:
    source = _read(NATIVE_INTEGRATION_TESTS / "M3NativeIntegrationTests.swift")
    required_functions = {
        "testFrameFloodStaysBoundedAndStopStillInhibitsNewEvents",
        "testStalledInferenceDoesNotDelayStopOrCleanup",
        "testReconnectRequiresNewGenerationAndRejectsStaleOrDuplicateIntents",
        "testStopMidDragLeavesNoHeldButtonAndNoNewEvents",
        "testCutoffLatencyReportSeparatesIntervalsWithRawCounts",
        "testTapHealthLossAndPermissionRevocationBlockTheNextDispatch",
    }
    for name in sorted(required_functions):
        assert f"func {name}(" in source, f"NativeIntegrationTests is missing {name}"


# MARK: - Action surface


def test_every_frozen_action_type_is_handled_explicitly_by_the_native_actuator() -> None:
    source = _read(ACTUATOR_ROOT / "HIDActuator.swift")
    types_source = _read(ACTUATOR_ROOT / "ActuatorTypes.swift")
    python_values = {member.value for member in ActionType}
    assert python_values == set(ACTION_SWIFT_CASES), (
        "the Swift action map drifted from pip_core ActionType: "
        f"{sorted(python_values ^ set(ACTION_SWIFT_CASES))}"
    )
    flat_actuator = re.sub(r"\s+", " ", source)
    flat_types = re.sub(r"\s+", " ", types_source)
    for raw_value in sorted(python_values):
        swift_case = ACTION_SWIFT_CASES[raw_value]
        handled = re.search(rf"case [^:]{{0,200}}\.{swift_case}\b", flat_actuator)
        assert handled is not None, (
            f"HIDActuator dispatch switch does not handle {raw_value} (.{swift_case})"
        )
        classified = re.search(rf"case [^:]{{0,200}}\.{swift_case}\b", flat_types)
        assert classified is not None, (
            f"ActuatorTypes actuatorClass switch does not classify {raw_value}"
        )


def test_hid_actuator_emits_only_schema_ack_statuses_and_never_auto_retries() -> None:
    source = _read(ACTUATOR_ROOT / "HIDActuator.swift")
    for status in ("posted", "rejected", "canceled"):
        assert f"status: .{status}" in source or f'status: .{status}' in source, (
            f"HIDActuator never emits the {status} acknowledgement"
        )
    assert "postOutcomeUnknown" in source
    assert "never retried automatically" in source
    assert "DispatchAck" in source
    assert "ack.validate()" in source
    assert "pre_dispatch_check" in source
    assert "retry(" not in source
    assert "for attempt" not in source
    assert "performAdditionalCutoffCleanup" in _read(
        ACTUATOR_ROOT / "ClipboardCoordinator.swift"
    )


# MARK: - Pre-dispatch gate and approval binding


def test_gate_rechecks_every_approval_grant_field_and_native_hash() -> None:
    gate = _read(ACTUATOR_ROOT / "PreDispatchGate.swift")
    recheck = _read(ACTUATOR_ROOT / "ApprovalGrantRecheck.swift")
    combined = gate + "\n" + recheck
    required_fields = {
        "grantId",
        "proposalId",
        "observationId",
        "observationHash",
        "sessionId",
        "generation",
        "boundTargetHash",
        "boundPayloadHash",
        "scope",
        "grantedAtMS",
        "expiresAtMS",
        "displayedContentFingerprint",
        "dispatchId",
        "originTrust",
        "origin",
    }
    for field in sorted(required_fields):
        assert f"grant.{field}" in recheck, f"ApprovalGrantRecheck never reads grant.{field}"

    assert "ApprovalGrantRecheck.failure" in gate
    assert "IntentBindingCheck.failure" in gate
    assert "CanonicalProposalHash.targetHash" in gate
    assert "CanonicalProposalHash.payloadHash" in gate
    assert "recomputedTargetHash" in combined
    assert "recomputedPayloadHash" in combined

    for token in (
        "safety.isInhibited",
        "safety.generation",
        "tapHealth.tapHealth",
        "isAutomationAllowed",
        "actuatorPermissions",
        "canDispatchNativeInput",
        "modeGuard.validate",
        "checkStability",
        "geometryEpoch",
        "scopedWindowVisible",
        "scopedWindowIsFrontmost",
        "localPatchShiftPoints",
        "maxFrameAgeMS",
        "dispatchRegistry.claim",
    ):
        assert token in gate, f"PreDispatchGate is missing check {token}"
    assert "PatchComparisonVerdict" in _read(ACTUATOR_ROOT / "StabilityCheck.swift")


def test_gate_rejects_non_screen_origin_scope_expiry_and_duplicate_dispatch() -> None:
    recheck = _read(ACTUATOR_ROOT / "ApprovalGrantRecheck.swift")
    gate = _read(ACTUATOR_ROOT / "PreDispatchGate.swift")
    assert "originTrust != .untrustedScreen" in recheck
    assert "originTrust != .memory" in recheck
    assert "allowedOrigins.contains(grant.origin)" in recheck
    assert 'grant.scope == singleDispatchScope' in recheck
    assert "context.nowMS < grant.expiresAtMS" in recheck
    assert "displayedContentFingerprint" in recheck
    assert "displayedFingerprintUnattested" in recheck
    assert "duplicateDispatchId" in gate
    assert "SingleUseDispatchRegistry" in gate
    assert "case .duplicate:" in gate
    types = _read(ACTUATOR_ROOT / "ActuatorTypes.swift")
    claim_body = _function_body(types, "public func claim(_ dispatchId: String)")
    assert "consumed.contains(dispatchId)" in claim_body
    assert "consumed.insert(dispatchId)" in claim_body
    assert "consumed.remove" not in claim_body, "a consumed dispatch id must never be forgotten"


def test_canonical_hash_algorithm_matches_independent_python_fixtures() -> None:
    source = _read(ACTUATOR_ROOT / "CanonicalProposalHash.swift")
    assert "JSONEncoder" not in _strip_comments_and_strings(source)
    assert "PipDigest.sha256Hex" in source
    assert "sorted { $0.0 < $1.0 }" in source
    assert 'text += ".0"' in source
    assert "case .absent(let field):" in source
    assert "nonFiniteNumber" in source

    python_fixtures: list[tuple[Any, str]] = [
        (None, "74234e98afe7498fb5daf1f36ac2d78acc339464f950703b8c019892f982b90b"),
        (
            {
                "coordinates": None,
                "element_ref": None,
                "region": {"x": 100.0, "y": 200.0, "width": 40.0, "height": 20.0},
            },
            "5e747fe3dab70bbcfe759cc9018c67f659d18831af0f45b89973b246b278a828",
        ),
        (
            {
                "duration_ms": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "keys": ["cmd", "shift", "t"],
                "scroll_dx": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "scroll_dy": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "text": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
            },
            "f3dc6f02d7baf2a5203c9a34b9829c7b9294ebec4a7a804331d62c72100d8c38",
        ),
        (
            {
                "duration_ms": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "keys": None,
                "scroll_dx": 0.0,
                "scroll_dy": -120.0,
                "text": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
            },
            "d042d3e3003aede29f11ed28b7b81e07d6a9032b79381046256f42c3df59f0ad",
        ),
        (
            {
                "duration_ms": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "keys": None,
                "scroll_dx": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "scroll_dy": {
                    "absent_reason": "not_applicable",
                    "field_hint": None,
                    "type_hint": None,
                },
                "text": 'line one\nline "two" \\ ünïcode',
            },
            "7a4ccd2102afabc2c8d7d862103edb693f23cb8b0bf8c2406431f1158771759c",
        ),
    ]
    swift_tests = _read(ACTUATOR_TESTS / "CanonicalProposalHashTests.swift")
    for fixture, expected in python_fixtures:
        canonical = json.dumps(
            fixture, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        actual = hashlib.sha256(canonical).hexdigest()
        assert actual == expected, "fixture hash drifted from the pinned Swift expectation"
        assert expected in swift_tests, (
            f"CanonicalProposalHashTests.swift does not pin the Python hash {expected}"
        )


# MARK: - Takeover tap / privacy / recovery


def test_takeover_tap_is_listen_only_on_a_dedicated_run_loop_and_handles_disable_events() -> None:
    source = _read(SAFETY_ROOT / "TakeoverEventTap.swift")
    assert "options: .listenOnly" in source
    assert "Thread {" in source
    assert "CFRunLoopGetCurrent" in source
    assert "CFRunLoopRun()" in source
    assert "CGEvent.tapCreate" in source
    disable_map = {
        "tapDisabledByTimeout": "disabledByTimeout",
        "tapDisabledByUserInput": "disabledByUserInput",
    }
    for event_type, health_case in disable_map.items():
        assert f"case .{event_type}:" in source, f"tap does not handle {event_type}"
        assert f"noteDisabled(.{health_case}" in source
    assert "CGEvent.tapEnable(tap: tap, enable: true)" in source
    assert "CGEvent.tapEnable(tap: tap, enable: false)" in source
    assert "func reenableTap() -> Bool" in source

    monitor = _function_body(source, "public func attemptRecovery(atMS: Int? = nil)")
    listen_guard = monitor.find("guard authorization.listenAccessGranted() else")
    reenable_call = monitor.find("reenabler.reenableTap()")
    assert listen_guard >= 0, "recovery must check live listen permission"
    assert reenable_call > listen_guard, "re-enable must occur only after the permission guard"
    assert "reportPermissionRevoked" in monitor[listen_guard:reenable_call]
    assert "authorization.canReenableTap()" in monitor
    revoked_guard = (
        "state.status = .permissionRevoked" in monitor
        or "current != .permissionRevoked" in monitor
    )
    assert revoked_guard
    assert "minReenableIntervalMS" in monitor

    assert "com.apple.screenIsLocked" in source
    assert "let maxHeartbeatAgeMS" in source or "maxHeartbeatAgeMS" in source
    assert "isAutomationAllowed" in source
    assert "isUnexpectedSteal" in _read(SAFETY_ROOT / "FocusTakeoverMonitor.swift")
    assert "reportUnexpectedFocusSteal" in source

    watchdog = _read(SAFETY_ROOT / "TakeoverEventTap.swift")
    assert "markWatchdogLoss" in watchdog
    assert "TakeoverTapWatchdog" in watchdog


def test_takeover_tap_observations_retain_no_keycodes_characters_or_logs() -> None:
    source = _read(SAFETY_ROOT / "TakeoverEventTap.swift")
    properties = _struct_properties(source, "TakeoverObservation")
    assert properties == {"timestampMS", "eventClass", "origin"}, (
        f"TakeoverObservation gained unexpected fields: {sorted(properties)}"
    )
    event_properties = _struct_properties(source, "TapInputEvent")
    assert "keyCode" not in event_properties
    assert "characters" not in event_properties
    assert "text" not in event_properties

    stripped = _strip_comments_and_strings(source)
    forbidden_fields = (
        "keyCode",
        "keycode",
        "keyIdentity",
        "characters",
        "charactersIgnoringModifiers",
        "unicodeString",
        "typedText",
        "keyboardEventKeycode",
    )
    declarations = re.findall(
        r"\b(?:let|var)\s+(\w+)\s*:\s*[^\n=]+",
        stripped,
    )
    for field in forbidden_fields:
        assert field not in declarations, (
            f"TakeoverEventTap.swift declares a retained field named {field}"
        )
    for field in forbidden_fields:
        if field == "keyboardEventKeycode":
            # Reading the virtual key in the callback is required for ephemeral chord
            # matching; it must not be stored or logged, which the declaration scan
            # and the absence of logging calls already prove.
            continue
        assert f".{field}" not in stripped, (
            f"TakeoverEventTap.swift reads or logs key identity via .{field}"
        )
    assert "print(" not in stripped
    assert "NSLog(" not in stripped
    assert "os_log(" not in stripped
    assert "Logger(" not in stripped
    assert "TakeoverObservation(" in stripped
    assert "recording" not in stripped.lower()
    assert "TapInputEvent(" in stripped
    # Emergency chord matching is ephemeral: it is called with a value and never
    # assigned into a stored observation.
    assert "emergencyChordMatcher.matches(" in stripped
    assert "keyIdentity:" in stripped
    # The chord configuration itself lives in EmergencyChord.swift, not the tap.
    chord_source = _read(SAFETY_ROOT / "EmergencyChord.swift")
    assert "keyIdentity" in chord_source
    chord_block = _struct_block(chord_source, "EmergencyChord")
    chord_properties = re.findall(r"public let (\w+):", chord_block)
    assert set(chord_properties) == {"modifiers", "keyIdentity"}


def test_health_log_and_audit_log_cannot_store_input_content() -> None:
    health = _read(SAFETY_ROOT / "SafetyHealthLog.swift")
    assert _struct_properties(health, "SafetyHealthEvent") == {
        "kind",
        "reason",
        "generation",
        "count",
        "recordedAtMS",
    }
    for forbidden in ("keyCode", "characters", "text", "payload"):
        assert f"public let {forbidden}:" not in health

    audit = _read(ACTUATOR_ROOT / "ActuatorTypes.swift")
    assert _struct_properties(audit, "ActuatorAuditEntry") == {
        "sequence",
        "dispatchId",
        "actionType",
        "status",
        "preDispatchCheck",
        "postedTaskEventCount",
        "suppressedTaskEventCount",
        "cleanupReleaseCount",
        "recordedAtMS",
        "detail",
    }
    for forbidden in ("text", "payload", "characters", "keyCode", "clipboard"):
        assert f"public let {forbidden}:" not in _struct_block(audit, "ActuatorAuditEntry")
    assert "exportJSON" in audit
    assert "String(describing:" not in audit


def test_secure_field_guard_pauses_on_secure_input_and_never_records_text() -> None:
    source = _read(ACTUATOR_ROOT / "SecureFieldGuard.swift")
    assert "IsSecureEventInputEnabled()" in source
    assert "case .secure:" in source
    assert "SecureFieldDecision.refuse" in source or ".refuse(" in source
    assert "redactionRequired: true" in source
    assert "print(" not in source
    assert "Logger" not in source
    actuator = _read(ACTUATOR_ROOT / "HIDActuator.swift")
    assert "secureFieldGuard.evaluate()" in actuator
    assert "secureFieldRefused" in actuator
    assert "auditLog" in actuator
    assert "secureFieldGuard.evaluate()" in actuator
    clipboard = _read(ACTUATOR_ROOT / "ClipboardCoordinator.swift")
    assert "performAdditionalCutoffCleanup" in clipboard
    assert "cancelAndRestoreNow" in clipboard
    pending = _struct_block(clipboard, "Pending")
    assert "text" not in pending.lower(), "clipboard coordinator must not retain the pasted text"
    assert "snapshot" in pending


# MARK: - Stop / cleanup / telemetry


def test_native_safety_controller_uses_an_atomic_lock_free_of_python_or_ui_waits() -> None:
    source = _read(SAFETY_ROOT / "NativeSafetyController.swift")
    assert "import os" in source
    assert "OSAllocatedUnfairLock" in source
    inhibit_body = _function_body(
        source,
        "public func inhibit(\n        reason: TakeoverReason,",
    )
    assert "lock.withLockUnchecked" in inhibit_body
    assert "recordDetectionToInhibit" in inhibit_body
    assert "recordDetectionToCleanupPosted" in inhibit_body
    assert "releaseAllHeldInput" in inhibit_body
    assert "notifier?.notifyCutoff" in inhibit_body
    # The latch, cleanup and telemetry all happen before the notifier is called.
    latch_index = inhibit_body.index("state.inhibited = true")
    notify_index = inhibit_body.index("notifier?.notifyCutoff")
    assert latch_index < notify_index
    assert inhibit_body.index("releaseAllHeldInput") < notify_index
    for forbidden in (
        "URLSession",
        "DispatchQueue.main",
        "Thread.sleep",
        "Python",
        "socket",
        ".sync",
        "await ",
        "Tensor",
    ):
        assert forbidden not in inhibit_body, f"cutoff path must not depend on {forbidden}"
    assert "AsyncCutoffNotifier" in source
    assert "queue.async" in source
    assert "admitTaskEvent()" in source
    assert "func rearm(permissionsValid: Bool, freshObservation: Bool)" in source
    assert "guard permissionsValid && freshObservation" in source


def test_modifier_and_button_tracker_releases_every_held_identifier_on_cutoff() -> None:
    source = _read(SAFETY_ROOT / "ModifierAndButtonTracker.swift")
    modifier_start = source.index("public enum HeldModifier")
    modifiers = set(re.findall(
        r"case (\w+)",
        _extract_block(source, source.index("{", modifier_start)),
    ))
    assert modifiers >= {"shift", "control", "option", "command", "function"}
    button_start = source.index("public enum HeldMouseButton")
    buttons_block = _extract_block(source, source.index("{", button_start))
    assert set(re.findall(r"case (\w+)", buttons_block)) >= {"left", "right", "middle"}

    release = _function_body(source, "public func releaseAllHeldInput(atMS: Int)")
    assert "state.pipModifiers.removeAll" in release
    assert "state.pipButtons.removeAll" in release
    assert "postModifierRelease" in release
    assert "postMouseButtonRelease" in release
    assert "alreadyPostedTaskEventsAudited: true" in release
    assert "state.pipButtons.removeAll" in release
    assert release.index("state.pipButtons.removeAll") < release.index("postMouseButtonRelease")

    poster_index = source.index("public final class CoreGraphicsHeldInputReleasePoster")
    poster = source[poster_index:]
    assert "keyDown: false" in poster
    assert "keyDown: true" not in poster
    assert "button.upEventType" in poster
    assert "leftMouseDown" not in poster
    assert "rightMouseDown" not in poster
    assert "otherMouseDown" not in poster
    assert ".leftMouseUp" in source
    assert ".rightMouseUp" in source
    assert ".otherMouseUp" in source
    assert "keyboardEventSource" in poster
    assert "event.post(tap: .cghidEventTap)" in poster


def test_cutoff_telemetry_reports_both_intervals_with_raw_counts_and_target_gate() -> None:
    source = _read(SAFETY_ROOT / "CutoffLatencyTelemetry.swift")
    assert "public static let declaredTargetMS = 100" in source
    for field in ("sampleCount", "p50MS", "p95MS", "maxMS", "targetStatus"):
        assert f"public let {field}:" in source
    assert "targetVerifiedOnHardware" in source
    assert "targetVerifiedOnHardware: false" in source
    assert "insufficient_samples" in source
    assert "recordDetectionToInhibit" in source
    assert "recordDetectionToCleanupPosted" in source
    assert "not an OS delivery-time guarantee" in source
    assert "inhibitSamples" in source
    assert "cleanupSamples" in source
    assert "removeFirst" in source


# MARK: - Modes, permissions and capabilities


def test_execution_mode_guard_withholds_handles_from_observe_predict_and_l4() -> None:
    source = _read(ACTUATOR_ROOT / "ExecutionModeGuard.swift")
    types = _read(ACTUATOR_ROOT / "ActuatorTypes.swift")
    mode_block = _function_body(types, "public var mayPostNativeInput: Bool")
    true_case = mode_block[mode_block.index("case .step, .boundedAutonomy:") :]
    true_case = true_case[: true_case.index("return true") + len("return true")]
    false_case = mode_block[mode_block.index("case .observe, .predict, .l4:") :]
    assert "return true" in true_case
    assert "return false" in false_case
    assert "return true" not in false_case

    issue = _function_body(source, "public func issueHandle(")
    assert "guard mode.mayPostNativeInput else { return nil }" in issue
    assert "state.mode == mode" in issue
    set_mode = _function_body(source, "public func setMode(_ mode: ActuatorExecutionMode)")
    assert "if !mode.mayPostNativeInput" in set_mode
    assert "state.issued.removeAll" in set_mode

    mode_tests = _read(ACTUATOR_TESTS / "ExecutionModeGuardTests.swift")
    assert "testPredictAndL4NeverReceiveAnActuatorHandle" in mode_tests
    assert ".predict, .l4, .observe" in mode_tests


def test_permission_controllers_never_prompt_during_status_queries() -> None:
    accessibility = _read(PERMISSIONS_ROOT / "Accessibility.swift")
    status_body = _function_body(accessibility, "public func accessibilityStatus()")
    assert "AXIsProcessTrustedWithOptions" in status_body
    assert "false" in status_body
    assert "true" not in status_body.replace("false", "")
    request_body = _function_body(
        accessibility, "public func requestAccessibilityIfUserInitiated()"
    )
    assert "AXIsProcessTrustedWithOptions" in request_body
    assert "true" in request_body
    assert "UserInitiated" in accessibility

    input = _read(PERMISSIONS_ROOT / "InputMonitoring.swift")
    assert "IOHIDCheckAccess(kIOHIDRequestTypeListenEvent)" in input
    assert "CGPreflightListenEventAccess()" in input
    listen_body = _function_body(input, "public func listenStatus()")
    assert "IOHIDRequestAccess(" not in listen_body
    assert "requestListenAccessIfUserInitiated" not in listen_body
    request_input = _function_body(
        input, "public func requestListenAccessIfUserInitiated()"
    )
    assert "IOHIDRequestAccess(kIOHIDRequestTypeListenEvent)" in request_input

    registry = _read(PERMISSIONS_ROOT / "PermissionRegistry.swift")
    refresh_body = _function_body(registry, "public func refresh() -> ActuatorPermissionSnapshot")
    assert "request" not in refresh_body.lower()
    assert "screenRecording" in refresh_body
    assert "accessibility" in refresh_body
    assert "inputMonitoringListen" in refresh_body
    assert "inputMonitoringPost" in refresh_body
    capabilities_body = _function_body(registry, "public func capabilities(")
    assert "canDispatchNativeInput" in capabilities_body
    assert "tapReady" in capabilities_body
    assert "maxHeartbeatAgeMS" in capabilities_body
    assert "offlineFallbackAvailable: true" in capabilities_body
    assert "blockedReasons" in capabilities_body
    assert "IOHIDRequestAccess" not in refresh_body
    assert "requestListening" not in refresh_body


def test_permission_registry_tests_prove_separation_and_revocation() -> None:
    tests = _read(ACTUATOR_TESTS / "PermissionRegistryTests.swift")
    for name in (
        "testRefreshingNeverPromptsForAnyPermission",
        "testMissingTapHealthBlocksAutomationEvenWithAllPermissions",
        "testInputMonitoringIsNotImpliedByScreenRecordingOrAccessibility",
        "testRevocationTransitionIsCountedOnce",
        "testLiveTapRecoveryRequiresCurrentAccessAndValidScope",
    ):
        assert f"func {name}(" in tests, f"PermissionRegistryTests is missing {name}"


def test_clipboard_transaction_restores_and_never_persists_text() -> None:
    source = _read(ACTUATOR_ROOT / "ClipboardCoordinator.swift")
    assert "snapshot()" in source
    assert "restore(_ snapshot: PasteboardSnapshot)" in source
    assert "leftUserClipboard" in source
    assert "clearContents()" in source
    assert "DispatchWorkItem" in source
    assert "scheduledRestore?.cancel()" in source
    assert "print(" not in source
    assert "Logger" not in source


def test_hid_event_stamp_distinguishes_pip_generated_from_physical_input() -> None:
    types = _read(ACTUATOR_ROOT / "ActuatorTypes.swift")
    assert "public struct HIDEventStamp" in types
    assert "public static let magic" in types
    assert "public static let nonceMask" in types
    assert "case actuator" in types and "case ui" in types
    assert "public static func decode(_ userData: Int64)" in types
    assert "isPipGenerated" in types
    sink = _read(ACTUATOR_ROOT / "HIDEventSink.swift")
    # The event source is stamped through the modern `CGEventSource.userData`
    # property; `CGEventSourceSetUserData` was obsoleted in Swift 3 and is a hard
    # compile error on the current macOS SDK.
    assert "source.userData = stamp.userData" in sink
    assert ".eventSourceUserData" in sink
    assert "stamp.userData" in sink
    tracker = _read(SAFETY_ROOT / "ModifierAndButtonTracker.swift")
    assert "stamp.userData" in tracker, "cleanup releases must also be stamped as Pip events"
    tap = _read(SAFETY_ROOT / "TakeoverEventTap.swift")
    assert "HIDEventStamp.decode(" in tap
    assert "stampedOrigin == nil" in tap


def test_actuator_exposes_full_gesture_surface_and_rejects_effectless_actions() -> None:
    actuator = _read(ACTUATOR_ROOT / "HIDActuator.swift")
    for signature in (
        "public func dispatch(",
        "public func middleClick(",
        "public func focusWindow(",
        "public func raiseApp(",
        "maxDragDistancePoints",
        "dragSteps",
        "smoothScroll",
        "TextInjectionPolicy.shouldPaste",
        "TextInjectionPolicy.isWithinBounds",
        "KeyChordDecoder.decode",
        "secureFieldGuard.evaluate()",
        "clipboard.beginPaste",
        "clipboard.cancelAndRestoreNow",
        "tracker.noteModifierPressed",
        "tracker.noteButtonPressed",
        "admitTaskEvent()",
    ):
        assert signature in actuator, f"HIDActuator is missing {signature}"
    types = _read(ACTUATOR_ROOT / "ActuatorTypes.swift")
    flat_types = re.sub(r"\s+", " ", types)
    for case_name in ("wait", "finish", "abort"):
        assert re.search(rf"case [^:]{{0,120}}\.{case_name}\b", flat_types)
    assert ".noDesktopEffect" in types
    assert "actuatorClass == .desktopEffect" in actuator
    key_chord = _read(ACTUATOR_ROOT / "KeyChord.swift")
    assert "a key chord may contain exactly one non-modifier key" in key_chord
    assert "maxTokens = 8" in key_chord


def test_drag_requires_a_bounded_destination_and_coordinate_seam_fails_closed() -> None:
    stability = _read(ACTUATOR_ROOT / "StabilityCheck.swift")
    assert "UnavailableDragPlanResolver" in stability
    assert "bounded drag needs a destination" in stability
    assert "maxDragDistancePoints" in _read(ACTUATOR_ROOT / "HIDActuator.swift")
    assert "case .imagePixels:" in stability
    assert "return nil" in _function_body(
        stability,
        "public func desktopPoint(",
    )


def test_native_gesture_partial_post_audits_unresolved_and_throws_post_outcome_unknown() -> None:
    source = _read(ACTUATOR_ROOT / "HIDActuator.swift")
    body = _function_body(source, "private func nativeGesture(")

    partial_check = "if progress.failed, progress.posted > 0 {"
    assert partial_check in body, (
        "nativeGesture must check for a partial post before returning rejected"
    )
    assert "status: \"unresolved\"" in body
    assert "HIDActuatorError.postOutcomeUnknown(detail)" in body
    assert "never retried automatically" in body
    partial_index = body.index(partial_check)
    rejected_index = body.index("if progress.failed {")
    assert partial_index < rejected_index, (
        "the partial-post unresolved branch must run before the plain failed branch"
    )
    partial_block = _extract_block(body, body.index("{", partial_index))
    assert "audit(" in partial_block
    assert "status: \"unresolved\"" in partial_block
    assert "progress: progress" in partial_block
    assert "HIDActuatorError.postOutcomeUnknown(detail)" in partial_block
    assert "clearFocusExpectation()" in body
    assert body.index("clearFocusExpectation()") < partial_index

    tests = _read(ACTUATOR_TESTS / "HIDActuatorTests.swift")
    assert "func testMiddleClickPartialPostThrowsPostOutcomeUnknownWithoutRetry(" in tests
    assert "case .postOutcomeUnknown = actuatorError" in tests
    assert 'XCTAssertEqual(harness.audit.snapshot.last?.status, "unresolved")' in tests
    assert "harness.sink.failOnEvent = 2" in tests
