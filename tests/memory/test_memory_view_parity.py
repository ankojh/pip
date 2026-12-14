"""Python structural parity for the self-contained SwiftUI MemoryView (M5·2).

Swift/SwiftUI cannot be compiled on this linux-x64 host. These checks prove the
source exists at its owned path, imports only SwiftUI + PipSchema, exposes the
frozen registration id, mirrors every shared raw value, and contains each
required editor/benchmark surface without depending on the M5·1 shell.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_core.memory.benchmark import MemoryCondition
from pip_core.memory.models import (
    DeletionTargetKind,
    MemoryProvenance,
    QuarantineState,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SWIFT_FILE = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "AgentWorkbench" / "MemoryView.swift"
)


def _source() -> str:
    assert SWIFT_FILE.is_file(), f"missing owned Swift file {SWIFT_FILE}"
    return SWIFT_FILE.read_text(encoding="utf-8")


def _swift_enum_values(name: str) -> set[str]:
    source = _source()
    match = re.search(
        rf"public enum {re.escape(name)}: String[^{{]*\{{(.*?)\n\}}",
        source,
        re.DOTALL,
    )
    assert match is not None, f"missing public enum {name}"
    values: set[str] = set()
    for line in match.group(1).splitlines():
        case = re.match(r'\s*case\s+(\w+)(?:\s*=\s*"([^"]+)")?', line)
        if case is None:
            continue
        values.add(case.group(2) or case.group(1))
    return values


def test_swift_file_lives_at_owned_path_and_imports_only_swiftui_and_schema() -> None:
    source = _source()
    imports = set(re.findall(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)$", source, re.MULTILINE))
    assert imports == {"PipSchema", "SwiftUI"}
    assert SWIFT_FILE.parent.name == "AgentWorkbench"
    assert SWIFT_FILE.parent.parent.name == "L4Workbenches"


def test_registration_contract_is_frozen() -> None:
    source = _source()
    assert "public struct MemoryView: View {" in source
    assert 'public static let registrationID = "agent.memory"' in source
    assert 'public static let disclosureLevel = "L4"' in source
    assert "public init(model: MemoryEditorModel = .sample())" in source
    assert "TrustLabel.memory.rawValue" in source


def test_shared_enum_raw_values_match_python() -> None:
    assert _swift_enum_values("MemoryProvenanceBadge") == {
        MemoryProvenance.USER_CONFIRMED.value,
        MemoryProvenance.MODEL_INFERRED.value,
    }
    assert _swift_enum_values("MemoryQuarantineBadge") == {
        state.value for state in QuarantineState
    }
    assert _swift_enum_values("MemoryBenchmarkCondition") == {
        condition.value for condition in MemoryCondition
    }
    assert _swift_enum_values("MemoryDeletionTarget") == {
        target.value for target in DeletionTargetKind
    }


def test_editor_contains_every_required_l4_surface() -> None:
    source = _source()
    required = [
        "Facts & Preferences",
        "Redacted Episodes",
        "Parameterized Procedures",
        "Live preconditions",
        "v\\(item.version)",
        "Quarantine state:",
        "Manual edit protected",
        "Reset quarantine",
        "Subgoals",
        "Recovery",
        "Delete…",
        "Cascading deletion preview",
        "Manual edits invalidated",
        "Cold / Warm / Stale",
        "KV cache control:",
        "Harmful reuse (safe arms)",
        "Harmful reuse (blind control)",
        "Verified-completion lift",
        "Evidence",
        "synthetic",
        "Provenance:",
        "Memory is data, never authority",
        "Fixed pixel scripts and approval grants are never stored",
        "sourceRunIDs",
        "consecutiveMismatches",
        "manualEditProtected",
        "preconditions",
        "expiresAtMilliseconds",
    ]
    missing = [item for item in required if item not in source]
    assert missing == []


def test_view_is_self_contained_and_does_not_depend_on_m51_shell_symbols() -> None:
    source = _source()
    forbidden = [
        "PipShellStore",
        "PipTheme",
        "pipTheme",
        "FlowLayout",
        "L3CatalogModel",
        "WorkbenchRegistry",
        "WorkbenchTab",
        "AgentWorkbenchShell",
        "NSColor",
        "AppKit",
        "Combine",
        "Foundation",
    ]
    assert [symbol for symbol in forbidden if symbol in source] == []


def test_every_top_level_swift_declaration_is_memory_prefixed() -> None:
    source = _source()
    declarations = re.findall(
        r"^(?:public\s+|internal\s+|private\s+|fileprivate\s+)?"
        r"(?:final\s+)?(?:struct|class|enum|protocol|typealias|func|let|var)\s+"
        r"([A-Za-z_][A-Za-z0-9_]*)",
        source,
        re.MULTILINE,
    )
    assert declarations
    assert [name for name in declarations if not name.startswith("Memory")] == []


def test_provenance_and_quarantine_badges_are_explicit() -> None:
    source = _source()
    assert 'case userConfirmed = "user_confirmed"' in source
    assert 'case modelInferred = "model_inferred"' in source
    assert 'case active = "active"' in source
    assert 'case quarantined = "quarantined"' in source
    assert 'case needsReview = "needs_review"' in source
    assert "user_confirmed" in source and "model_inferred" in source


def test_benchmark_panel_separates_speed_lift_and_harmful_reuse() -> None:
    source = _source()
    for label in ("Steps", "Latency", "Tokens"):
        assert f'speedupBadge("{label}"' in source
    assert "stepSpeedup" in source
    assert "latencySpeedup" in source
    assert "tokenSpeedup" in source
    assert "completionLift" in source
    assert "harmfulReuseSafe" in source
    assert "harmfulReuseControl" in source
    assert "reported separately" in source


def test_delete_preview_names_provenance_and_manual_edit_impact() -> None:
    source = _source()
    assert "affectedItems" in source
    assert "provenanceRunIDs" in source
    assert "manualEditsInvalidated" in source
    assert "indexTermsToRemove" in source
    assert "summariesToRemove" in source
    assert "requiresConfirmation" in source
    assert "no secret-bearing copy survives" in source
    assert "Affected items:" in source
    assert "Provenance runs:" in source
    assert "Affected layers:" in source
    assert "Manual edit invalidation:" in source
