"""L1 quick-control surface and unavailable-mode honesty checks (static + runtime)."""

from __future__ import annotations

import re

from pip_core.catalog import M1_CATALOG, M1_CONTROLS
from pip_core.catalog.controls import (
    EXECUTION_MODE_UNAVAILABLE_CHOICES,
    L1_CONTROL_IDS,
)
from pip_core.schemas import ConfigStage, DisclosureLevel
from pip_core.schemas.goldens import repo_root
from pip_eval.suites.m1_grounding import _l1_check


def _read(relative: str) -> str:
    return (repo_root() / relative).read_text(encoding="utf-8")


def test_python_catalog_has_five_l1_rows_and_honest_mode_choices() -> None:
    l1 = [
        item for item in M1_CONTROLS if item.disclosure_level is DisclosureLevel.L1
    ]
    assert tuple(item.item_id for item in l1) == L1_CONTROL_IDS
    assert len(l1) == 3
    assert set(EXECUTION_MODE_UNAVAILABLE_CHOICES) == {"step", "auto"}
    for reason in EXECUTION_MODE_UNAVAILABLE_CHOICES.values():
        assert "M2" in reason or "M3" in reason
    mode = M1_CATALOG.item("runtime.execution_mode")
    assert mode is not None
    assert mode.default_value == "observe"
    assert mode.stage is ConfigStage.EXECUTION
    check = _l1_check()
    assert check.passed is True, check.detail


def test_swift_l1_rows_match_the_documented_five() -> None:
    source = _read("app/PipApp/L1Popover/L1QuickControls.swift")
    row_block = re.search(
        r"public enum L1QuickRow:[^{]*\{(.*?)\n\}", source, re.DOTALL
    )
    assert row_block is not None
    cases = re.findall(r"^\s*case (\w+)(?: = \"([^\"]+)\")?\s*$", row_block.group(1), re.M)
    labels = [raw or name for name, raw in cases]
    assert labels == [
        "profile",
        "mode",
        "perception",
        "reasoning_effort",
        "action_budget",
    ]
    assert "L1QuickControlsModel.rows.count" not in source
    definitions = re.search(
        r"public static let definitions: \[L1RowDefinition\] = \[(.*?)\]",
        source,
        re.DOTALL,
    )
    assert definitions is not None
    defined_labels = re.findall(r'label: "([^"]+)"', definitions.group(1))
    assert defined_labels == [
        "Profile",
        "Mode",
        "Perception",
        "Reasoning Effort",
        "Action Budget",
    ]
    assert "Side Tools (L4)" in source
    assert "M5" in source


def test_swift_execution_and_reasoning_choices_are_explicitly_unavailable() -> None:
    source = _read("app/PipApp/L1Popover/L1QuickControls.swift")
    assert "public var unavailableReason: String?" in source
    assert "Step mode dispatches desktop input and arrives in M2; M1 is predict-only." in source
    assert "Auto mode arrives in M3; M1 is predict-only." in source
    assert "Off is not wired in M1; Low is the direct typed-action baseline." in source
    assert 'Button("\\(mode.displayName) — \\(reason)") {}' in source
    assert 'Button("\\(effort.displayName) — \\(reason)") {}' in source
    state = _read("app/PipApp/L0Bar/PipShellState.swift")
    assert "mode: PipExecutionMode = .observe" in state
    assert "if let reason = mode.unavailableReason" in state
    assert "if let reason = effort.unavailableReason" in state
    assert "return notice(&state, reason, unavailable: true)" in state


def test_swift_tests_cover_the_unavailable_modes_and_default() -> None:
    l1_tests = _read("app/Tests/PipAppTests/L1QuickControlsTests.swift")
    state_tests = _read("app/Tests/PipAppTests/PipShellStateTests.swift")
    for name in (
        "testUnavailableExecutionModesCarryTheirMilestones",
        "testReasoningOffIsDisabledWithItsRealMapping",
    ):
        assert name in l1_tests
    for name in (
        "testUnbuiltExecutionModesAreRejectedWithTheirMilestone",
        "testReasoningOffIsRejectedRatherThanMasqueradingAsBuilt",
    ):
        assert name in state_tests
    assert "XCTAssertEqual(state.mode, .observe)" in state_tests
