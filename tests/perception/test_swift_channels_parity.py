"""Structural parity checks for the native Swift perception channels (M4·1).

Swift cannot be compiled on linux-x64 (see AGENTS.md), so these tests verify
the committed native sources structurally: all channel files exist, payloads
are unconditionally tagged ``untrustedScreen``, channel raw values match the
Python fusion vocabulary, Keychain APIs are used without plaintext storage or
secret logging, and no collector prompts for permissions implicitly.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_core.perception.fusion import FusionChannel

CHANNELS_DIR = Path(__file__).resolve().parents[2] / "app" / "PipApp" / "Channels"

EXPECTED_FILES = (
    "ChannelContracts.swift",
    "AXElementCollector.swift",
    "VisionOCRCollector.swift",
    "WindowListCollector.swift",
    "BrowserDOMBridge.swift",
    "KeychainSecretStore.swift",
)


def _source(name: str) -> str:
    path = CHANNELS_DIR / name
    assert path.is_file(), f"missing Swift channel file {path}"
    return path.read_text(encoding="utf-8")


def _strip_comments(source: str) -> str:
    return "\n".join(
        line.split("//", 1)[0] for line in source.splitlines()
    )


def test_all_channel_files_exist_and_have_balanced_braces() -> None:
    assert CHANNELS_DIR.is_dir(), f"missing Swift channels directory {CHANNELS_DIR}"
    found = sorted(path.name for path in CHANNELS_DIR.glob("*.swift"))
    for expected in EXPECTED_FILES:
        assert expected in found, f"{expected} missing from {CHANNELS_DIR}"
    for path in sorted(CHANNELS_DIR.glob("*.swift")):
        source = path.read_text(encoding="utf-8")
        assert source.strip(), f"{path.name} is empty"
        assert source.count("{") == source.count("}"), f"{path.name} has unbalanced braces"
        assert "TODO" not in source and "FIXME" not in source


def test_channel_contracts_tag_every_payload_untrusted_screen() -> None:
    source = _source("ChannelContracts.swift")
    assert "public let trustLabel: TrustLabel" in source
    assert "self.trustLabel = .untrustedScreen" in source
    assert "decodedTrust == .untrustedScreen" in source
    assert "perception channel payloads are always untrusted_screen" in source
    assert "public let unavailableReason: ChannelUnavailableReason?" in source
    assert "public let capturedAtMonotonicMs: Int" in source
    assert "public let geometryEpoch: Int" in source
    assert "public let maxChannelAgeMs: Int" in source
    assert "age <= maxChannelAgeMs" in source
    assert "userPromptIssued" in source
    assert "user_prompt_issued" in source
    assert "userPromptIssued = false" in source
    assert "remote_opt_in" not in source  # Swift contract is local disclosure, not Python wire
    assert "requiresExplicitConsent" in source
    assert "secretStorage" in source

    for name in (
        "AXElementCollector.swift",
        "VisionOCRCollector.swift",
        "WindowListCollector.swift",
        "BrowserDOMBridge.swift",
    ):
        collector = _source(name)
        assert "PerceptionChannelPayload" in collector
        assert "TrustLabel.untrustedScreen" in collector
        assert "userPromptIssued" not in _strip_comments(collector) or "false" in collector


def test_swift_channel_kind_raw_values_match_python_fusion_vocabulary() -> None:
    source = _source("ChannelContracts.swift")
    match = re.search(
        r"public enum PerceptionChannelKind: String.*?\n\}", source, re.DOTALL
    )
    assert match is not None
    body = match.group(0)
    swift_values: set[str] = set()
    for case_name, raw_value in re.findall(r"case (\w+)(?: = \"([^\"]+)\")?", body):
        swift_values.add(raw_value or case_name)
    expected = {channel.value for channel in FusionChannel}
    assert swift_values == expected


def test_ax_collector_is_bounded_redacts_secure_fields_and_never_prompts() -> None:
    source = _source("AXElementCollector.swift")
    code = _strip_comments(source)
    assert "AXUIElementCreateApplication" in source
    assert "AXUIElementCopyAttributeValue" in source
    assert "kAXFocusedWindowAttribute" in source
    assert "kAXChildrenAttribute" in source
    assert "kAXPositionAttribute" in source
    assert "kAXSizeAttribute" in source
    assert "maxElements" in source and "maxDepth" in source
    assert "AXSecureTextField" in source
    assert "[redacted]" in source
    assert "secureRedacted: true" in source
    assert "kAXTrustedCheckOptionPrompt" in code
    assert re.search(
        r"kAXTrustedCheckOptionPrompt\.takeUnretainedValue\(\)\s+as String:\s*false",
        code,
    )
    assert "prompt: true" not in code
    assert "requestAccessibilityIfUserInitiated" not in code
    assert "requestAccessibility" not in code
    assert "AXIsProcessTrustedWithOptions" in code
    assert "AXIsProcessTrusted()" not in code or "AXIsProcessTrustedWithOptions" in code
    assert "case .denied" not in source
    assert "previouslyAuthorized ? .revoked : .denied" in source


def test_vision_ocr_collector_uses_local_vision_and_maps_to_desktop() -> None:
    source = _source("VisionOCRCollector.swift")
    assert "VNRecognizeTextRequest" in source
    assert "VNImageRequestHandler" in source
    assert "topCandidates(1)" in source
    assert "1.0 - Double(box.maxY)" in source
    assert "mapper.backingScale" in source
    assert "originDesktopPoints" in source
    assert "channel: .ocr" in source
    assert "URLSession" not in source
    assert "http://" not in source and "https://" not in source
    assert "CGRequestScreenCaptureAccess" not in source


def test_window_list_collector_excludes_pip_windows() -> None:
    source = _source("WindowListCollector.swift")
    assert "CGWindowListCopyWindowInfo" in source
    assert ".optionOnScreenOnly" in source
    assert ".excludeDesktopElements" in source
    assert "PipCaptureExclusionRegistry" in source
    assert "isRegistered(windowNumber:" in source
    assert "ProcessInfo.processInfo.processIdentifier" in source
    assert "ownerPID == ownPID" in source
    assert "channel: .windowList" in source
    assert "CGRequestScreenCaptureAccess" not in source


def test_browser_dom_bridge_is_disabled_by_default_and_honest() -> None:
    source = _source("BrowserDOMBridge.swift")
    assert "enabledByUser: Bool = false" in source
    assert "func isConnected()" in source
    assert "reason: .disabled" in source
    assert "reason: .disconnected" in source
    assert "channel: .dom" in source
    assert "TrustLabel.untrustedScreen" in source
    assert "URLSession" not in source
    code = _strip_comments(source)
    assert "URL(" not in code
    assert "open(" not in code


def test_keychain_secret_store_uses_security_apis_only() -> None:
    source = _source("KeychainSecretStore.swift")
    assert "import Security" in source
    assert "SecItemAdd" in source
    assert "SecItemCopyMatching" in source
    assert "SecItemDelete" in source
    assert "kSecClassGenericPassword" in source
    assert "kSecAttrService" in source
    assert "kSecAttrAccount" in source
    assert "kSecValueData" in source
    assert "kSecReturnData" in source
    assert "kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly" in source
    assert "errSecItemNotFound" in source
    assert "func storeSecret" in source
    assert "func readSecret" in source
    assert "func deleteSecret" in source
    assert "secretStorage = \"os_keychain\"" in _source("ChannelContracts.swift")
    for forbidden in (
        "UserDefaults",
        "NSUserDefaults",
        "FileManager",
        "write(to:",
        "String(contentsOf",
        "PropertyList",
        "print(",
        "NSLog(",
        "os_log",
        "Logger(",
    ):
        assert forbidden not in source, f"KeychainSecretStore must not use {forbidden!r}"


def test_no_channel_file_prompts_or_logs_secrets() -> None:
    forbidden_prompts = (
        "requestAccessibilityIfUserInitiated",
        "CGRequestScreenCaptureAccess",
        "AVCaptureDevice.requestAccess",
        "UNUserNotificationCenter",
        "kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true",
    )
    forbidden_storage_or_logging = (
        "UserDefaults",
        "NSUserDefaults",
        "FileManager",
        "write(to:",
        "String(contentsOf",
        "print(",
        "NSLog(",
        "os_log",
        "Logger(",
    )
    for name in EXPECTED_FILES:
        source = _source(name)
        code = _strip_comments(source)
        for token in forbidden_prompts:
            assert token not in code, f"{name} must not prompt implicitly ({token})"
        for token in forbidden_storage_or_logging:
            assert token not in code, f"{name} must not store/log secrets ({token})"
        if name != "KeychainSecretStore.swift":
            assert "SecItem" not in code, f"{name} must leave Keychain use to its store"


def test_swift_channel_files_are_present_in_shell_target_layout() -> None:
    # app/Package.swift compiles every non-Schemas/non-Main file under PipApp into
    # PipShell; the Channels directory therefore joins the shell target without a
    # separate manifest edit in this ticket.
    package = (CHANNELS_DIR.parent.parent / "Package.swift").read_text(encoding="utf-8")
    assert 'path: "PipApp"' in package
    assert 'exclude: ["Schemas", "Main"]' in package
    assert CHANNELS_DIR.is_dir()
