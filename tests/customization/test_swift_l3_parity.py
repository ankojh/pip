"""Structural parity between the Python catalog and the Swift L3 Inspector.

Swift is unavailable on this Linux host, so this suite proves the parts of the L3
Inspector that can be checked statically:

* the compiled-in `catalogJSON` literal is byte-equal (as JSON) to
  `export_catalog_json()`;
* every control id, stage, footer action and label exists on both sides;
* the five-common-control budget and the collapsed Advanced fold are present;
* the Swift resolution/fork records decode exactly the Python wire keys;
* the XCTest file covers the acceptance behaviours.

Behavioural Swift coverage lives in `app/Tests/PipAppTests/L3InspectorTests.swift`
and is run by `swift test` on macOS (unverified here).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pip_core.catalog import (
    FORK_PRESENTATION_KEYS,
    INSPECT_RECORDING_SUGGESTION,
    L3_ACTION_FOOTER,
    M1_CATALOG,
    M1_STAGES,
    MAX_COMMON_CONTROLS_PER_STAGE,
    ControlResolution,
    ControlStatus,
    catalog_document,
    resolve_controls,
)
from pip_core.catalog.controls import StageDescriptor
from pip_core.models.capabilities import CapabilityProbeReport
from pip_core.schemas.goldens import repo_root

APP_ROOT = repo_root() / "app"
INSPECTOR_ROOT = APP_ROOT / "PipApp" / "L3Inspector"
L3_MODEL_FILE = INSPECTOR_ROOT / "L3CatalogModel.swift"
L3_VIEW_FILE = INSPECTOR_ROOT / "L3StageTuningInspectorView.swift"
FORK_VIEW_FILE = INSPECTOR_ROOT / "ForkPreviewView.swift"
L3_TESTS_FILE = APP_ROOT / "Tests" / "PipAppTests" / "L3InspectorTests.swift"
L0_BAR_FILE = APP_ROOT / "PipApp" / "L0Bar" / "L0MinimalBarView.swift"
SHELL_STATE_FILE = APP_ROOT / "PipApp" / "L0Bar" / "PipShellState.swift"
L2_DRAWER_FILE = APP_ROOT / "PipApp" / "L2Drawer" / "L2StepDrawer.swift"
LADDER_FILE = APP_ROOT / "PipApp" / "Windows" / "KeyboardLadder.swift"

REQUIRED_SWIFT_TESTS = {
    "testCatalogDocumentDecodesEveryControlAndStage",
    "testCommonControlsNeverExceedFivePerStage",
    "testRequestedVersusEffectiveResolution",
    "testDisabledControlCarriesCapabilityReason",
    "testApplyNextStepRequiresPaused",
    "testFooterSeparatesPredictOnlyApplySaveAndReset",
    "testProfileDiffAndReset",
    "testBlockedReplayOffersInspectRecording",
    "testForkPreviewDecodesPythonPresentation",
    "testNumericEntryValidatesBounds",
}

FORBIDDEN_ACTUATOR_TOKENS = (
    "CGEventCreateMouseEvent",
    "CGEventPost",
    "pyautogui",
    "pynput",
    "NSEvent.mouseEvent",
    "AXUIElementPerformAction",
)


def _read(path: Path) -> str:
    assert path.is_file(), f"missing required Swift source {path}"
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


def _coding_keys(source: str, struct_name: str) -> set[str]:
    match = re.search(rf"public struct {struct_name}: [^{{]*\{{", source)
    assert match is not None, f"missing Swift record {struct_name}"
    coding_index = source.find("enum CodingKeys", match.end())
    assert coding_index > 0, f"{struct_name} has no CodingKeys"
    brace_index = source.find("{", coding_index)
    body = _extract_block(source, brace_index)
    keys: set[str] = set()
    for line in body.splitlines():
        case_match = re.match(r"\s*case (.+?)\s*$", line)
        if case_match is None:
            continue
        declaration = case_match.group(1)
        if ' = "' in declaration:
            _, _, raw_value = declaration.partition(' = "')
            keys.add(raw_value.rstrip('"'))
        else:
            keys.update(part.strip() for part in declaration.split(","))
    assert keys, f"{struct_name} CodingKeys is empty"
    return keys


def _enum_raw_values(source: str, name: str) -> set[str]:
    match = re.search(rf"public enum {name}: String, [^{{]*\{{", source)
    assert match is not None, f"missing Swift enum {name}"
    body = _extract_block(source, match.end() - 1)
    values = {
        raw or case_name
        for case_name, raw in re.findall(r"case (\w+)(?: = \"([^\"]+)\")?", body)
    }
    assert values, f"Swift enum {name} declares no cases"
    return values


def _catalog_json_from_swift() -> dict[str, object]:
    source = _read(L3_MODEL_FILE)
    match = re.search(
        r'public static let catalogJSON = """\n(.*?)\n\s*"""',
        source,
        re.DOTALL,
    )
    assert match is not None, "L3CatalogModel.swift has no catalogJSON literal"
    parsed = json.loads(match.group(1))
    assert isinstance(parsed, dict)
    return parsed


def test_python_resolution_report_exposes_every_swift_decoder_key(
    supported_probe: CapabilityProbeReport,
) -> None:
    report = resolve_controls(
        supported_probe,
        {"perception.input_resolution": 2048, "reasoning.effort": "high"},
        profile_id="default",
    )
    payload = report.model_dump(mode="json")
    model_source = _read(L3_MODEL_FILE)
    resolution_keys = _coding_keys(model_source, "L3ControlResolution")
    for resolution in payload["resolutions"]:
        assert resolution_keys <= set(resolution)
        assert resolution["status"] in {status.value for status in ControlStatus}
    assert _coding_keys(model_source, "L3ResolutionReport") <= set(payload)


def test_swift_catalog_json_matches_the_python_export_exactly() -> None:
    swift = _catalog_json_from_swift()
    python = catalog_document()
    assert swift == python
    assert swift["catalog_version"] == M1_CATALOG.catalog_version
    assert swift["max_common_controls_per_stage"] == MAX_COMMON_CONTROLS_PER_STAGE


def test_every_python_control_stage_and_action_exists_in_swift() -> None:
    swift = _catalog_json_from_swift()
    swift_ids = [control["item_id"] for control in swift["controls"]]
    python_ids = [item.item_id for item in M1_CATALOG.items]
    assert swift_ids == python_ids
    assert [stage["stage"] for stage in swift["stages"]] == [
        descriptor.stage.value for descriptor in M1_STAGES
    ]
    assert [action["action_id"] for action in swift["action_footer"]] == [
        action.action_id for action in L3_ACTION_FOOTER
    ]
    assert [action["label"] for action in swift["action_footer"]] == [
        action.label for action in L3_ACTION_FOOTER
    ]
    assert [profile["profile_id"] for profile in swift["profiles"]] == [
        "default",
        "precise",
        "fast",
    ]


def test_swift_record_coding_keys_match_the_python_wire_keys() -> None:
    model_source = _read(L3_MODEL_FILE)
    assert _coding_keys(model_source, "L3ControlResolution") == set(
        ControlResolution.model_fields
    )
    assert _coding_keys(model_source, "L3FooterAction") == set(
        type(L3_ACTION_FOOTER[0]).model_fields
    )
    assert _coding_keys(model_source, "L3StageDescriptor") == {
        "stage",
        "label",
        "order",
        "common_count",
        "advanced_count",
    }
    assert _coding_keys(model_source, "L3CatalogDocument") == {
        "schema_version",
        "catalog_version",
        "max_common_controls_per_stage",
        "stages",
        "controls",
        "action_footer",
        "profiles",
    }
    control_keys = _coding_keys(model_source, "L3Control")
    exported_control_keys = set(catalog_document()["controls"][0])
    assert control_keys == exported_control_keys
    assert _enum_raw_values(model_source, "L3ControlStatus") == {
        status.value for status in ControlStatus
    }
    assert set(StageDescriptor.model_fields) <= _coding_keys(
        model_source, "L3StageDescriptor"
    )


def test_swift_fork_preview_decodes_every_presentation_key() -> None:
    fork_source = _read(FORK_VIEW_FILE)
    assert _coding_keys(fork_source, "L3ForkPreview") == set(FORK_PRESENTATION_KEYS)
    assert len(FORK_PRESENTATION_KEYS) == 27
    for key in (
        "blocked_reason",
        "blocked_detail",
        "inspect_suggestion",
        "cache_key_changed",
        "baseline_unchanged",
    ):
        assert key in FORK_PRESENTATION_KEYS


def test_swift_enforces_the_stage_cap_and_the_advanced_fold() -> None:
    model_source = _read(L3_MODEL_FILE)
    view_source = _read(L3_VIEW_FILE)
    assert "maxCommonControlsPerStage = 5" in model_source
    assert "commonControls(in:" in model_source
    assert "advancedControls(in:" in model_source
    assert "audit(_ document: L3CatalogDocument)" in model_source
    assert "DisclosureGroup(isExpanded:" in view_source
    assert '"Advanced / Raw (\\(model.advancedCount) more)"' in view_source
    assert "Slider(" in view_source
    assert "TextField(" in view_source
    assert "modifiedBadge" in view_source
    assert "disabledReason(for:" in view_source
    assert "resetStage(" in view_source
    assert "resetField(" in view_source


def test_swift_footer_is_paused_only_and_never_dispatches_input() -> None:
    model_source = _read(L3_MODEL_FILE)
    assert 'case "apply_next_step":' in model_source
    assert "enabled = isPaused" in model_source
    assert "Apply Next Step is enabled only while the run is paused." in model_source
    assert 'case "predict_only":' in model_source
    assert "Predict Only (No Desktop Input)" in _catalog_json_from_swift_text()
    assert "dispatchesInput" in model_source
    view_source = _read(L3_VIEW_FILE)
    assert "frozenInputAvailable" in view_source
    assert "Switch to Inspect" not in view_source  # the fork preview owns that copy


def test_swift_blocked_replay_offers_inspect_recording() -> None:
    fork_source = _read(FORK_VIEW_FILE)
    assert "L3BlockedReplayNotice" in fork_source
    assert "Switch to Inspect recording" in fork_source
    assert "cannot be reconstructed" in fork_source
    assert "canSwitchToInspect" in fork_source
    assert "blockedReason" in fork_source
    assert "AbsentReason(rawValue:" in fork_source
    # The suggestion is byte-identical to the engine's typed error suggestion.
    match = re.search(
        r'public static let inspectSuggestion =\s*\n\s*"([^"]*)"\s*\n\s*\+ "([^"]*)"',
        fork_source,
    )
    assert match is not None
    assert match.group(1) + match.group(2) == INSPECT_RECORDING_SUGGESTION


def test_swift_tests_cover_the_acceptance_behaviours() -> None:
    tests = _read(L3_TESTS_FILE)
    for name in REQUIRED_SWIFT_TESTS:
        assert f"func {name}(" in tests, f"missing Swift test {name}"
    test_count = len(re.findall(r"func test\w+\(", tests))
    assert test_count >= 10
    assert "L3StageCapAudit.audit" in tests
    assert "footerAvailability(isPaused: false)" in tests
    assert "footerAvailability(isPaused: true)" in tests
    assert "disabledReason(for:" in tests
    assert "resetStage(" in tests
    assert "L3BlockedReplayNotice" in tests


def test_shell_attaches_the_l3_inspector_and_the_keyboard_chord() -> None:
    root_view = _read(L0_BAR_FILE)
    assert "L3StageTuningInspectorView(store: store)" in root_view
    ladder = _read(LADDER_FILE)
    assert "openStageTuning" in ladder
    assert "⌘⇧I" in ladder
    state = _read(SHELL_STATE_FILE)
    assert "case selectL3Stage(ConfigStage)" in state
    assert "state.l3Stage = chip.catalogStage" in state
    drawer = _read(L2_DRAWER_FILE)
    assert "var catalogStage: ConfigStage" in drawer
    # Every chip maps to a stage that actually has M1 controls.
    for stage in (".perception", ".reasoning", ".execution"):
        assert f"return {stage}" in drawer
    assert "return .context" not in drawer
    assert "return .memory" not in drawer


def test_l3_inspector_holds_no_actuator_path() -> None:
    for path in sorted(INSPECTOR_ROOT.glob("*.swift")):
        source = _read(path)
        for token in FORBIDDEN_ACTUATOR_TOKENS:
            assert token not in source, f"{path.name} references {token}"
    view_source = _read(L3_VIEW_FILE)
    assert "Zero Desktop Input" in _read(FORK_VIEW_FILE)
    assert "store.send(.notice" in view_source


def test_package_composition_does_not_need_a_new_target() -> None:
    package = _read(APP_ROOT / "Package.swift")
    assert 'path: "PipApp",\n            exclude: ["Schemas", "Main"]' in package
    for path in (L3_MODEL_FILE, L3_VIEW_FILE, FORK_VIEW_FILE):
        assert path.is_file()
        assert path.parent.name == "L3Inspector"


def _catalog_json_from_swift_text() -> str:
    match = re.search(
        r'public static let catalogJSON = """\n(.*?)\n\s*"""',
        _read(L3_MODEL_FILE),
        re.DOTALL,
    )
    assert match is not None
    return match.group(1)
