"""Static Swift parity/accessibility checks for M9·2 RSI Promotion views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate owned
source files, public view contracts, mirror enums, VoiceOver identifiers/labels,
isolation, sign-off/CAS/watchdog/search invariants and forbidden native tokens.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_workbenches.rsi import MutationTier
from pip_workbenches.rsi_extensions import WatchdogDirection, WatchdogOutcome

REPO_ROOT = Path(__file__).resolve().parents[2]
PROMOTION_ROOT = (
    REPO_ROOT
    / "app"
    / "PipApp"
    / "L4Workbenches"
    / "RSIStudio"
    / "Promotion"
)
SHELL_REGISTRY = (
    REPO_ROOT
    / "app"
    / "PipApp"
    / "L4Workbenches"
    / "Shell"
    / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "RSIPromotionWorkbenchView.swift": "RSIPromotionWorkbenchView",
    "SignOffDiffReviewView.swift": "SignOffDiffReviewView",
    "AncestorRollbackView.swift": "AncestorRollbackView",
    "WatchdogMonitorView.swift": "WatchdogMonitorView",
    "TierBCSearchView.swift": "TierBCSearchView",
}

ROOT_IDENTIFIERS = {
    "RSIPromotionWorkbenchView.swift": "rsi.promotion.root",
    "SignOffDiffReviewView.swift": "rsi.promotion.signoff.root",
    "AncestorRollbackView.swift": "rsi.promotion.rollback.root",
    "WatchdogMonitorView.swift": "rsi.promotion.watchdog.root",
    "TierBCSearchView.swift": "rsi.promotion.search.root",
}

FORBIDDEN_TOKENS = (
    "HIDActuator",
    "CGEvent",
    "postEvent",
    "AXUIElement",
    "NSPasteboard",
    "ScreenCaptureKit",
    "CapturePipeline",
    "PipIPCClient",
    "ApprovalGrant(",
    "dispatchApproved",
    "NSApp.activate",
    "makeKeyAndOrderFront",
    "import AppKit",
    "import PipActuator",
    "import Capture",
    "import Permissions",
    "import Safety",
    "NSColor",
    "WorkbenchPluginRegistry",
    "L4WorkbenchRegistry",
)


def _source(name: str) -> str:
    path = PROMOTION_ROOT / name
    assert path.is_file(), f"missing M9·2 Promotion Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def _enum_raw_values(source: str, enum_name: str) -> dict[str, str]:
    match = re.search(rf"public enum {enum_name}:[^{{]*\{{", source)
    assert match is not None, f"missing Swift enum {enum_name}"
    depth = 0
    body = ""
    for index in range(match.end() - 1, len(source)):
        character = source[index]
        if character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                body = source[match.end() : index]
                break
    cases: dict[str, str] = {}
    for line in body.splitlines():
        case_match = re.match(r'\s*case (\w+)(?: = "([^"]+)")?\s*$', line)
        if case_match is None:
            continue
        cases[case_match.group(1)] = case_match.group(2) or case_match.group(1)
    assert cases, f"Swift enum {enum_name} declares no cases"
    return cases


def test_required_m92_promotion_views_exist_self_contained() -> None:
    assert PROMOTION_ROOT.is_dir()
    assert {path.name for path in PROMOTION_ROOT.glob("*.swift")} == set(
        REQUIRED_FILES
    )
    for name, view_name in REQUIRED_FILES.items():
        source = _source(name)
        assert f"public struct {view_name}: View" in source
        imports = set(
            re.findall(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)$", source, re.MULTILINE)
        )
        assert imports == {"SwiftUI"}, f"{name} imports unexpected modules: {imports}"
        for reserved in (
            "struct MemoryView",
            "struct AgentWorkbenchView",
            "struct CompareTabView",
            "struct L4WorkbenchRootView",
            "struct L4WorkbenchShell",
            "struct RSIStudioView",
        ):
            assert reserved not in source
        assert "try? register(.rsi)" not in source
        assert "registry.register(.rsi)" not in source
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "try? register(.rsi)" not in registry
    assert "Promotion" not in registry
    assert "RSIPromotionWorkbenchView" not in registry


def test_no_forbidden_actuation_capture_or_native_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "PipActuator" not in source
        assert "ScreenCapture" not in source


def test_swift_enums_mirror_python_tiers_watchdog_and_signoff_modes() -> None:
    root = _source("RSIPromotionWorkbenchView.swift")
    tiers = _enum_raw_values(root, "RSIPromotionTier")
    assert list(tiers.values()) == [tier.value for tier in MutationTier]

    signoff = _source("SignOffDiffReviewView.swift")
    modes = _enum_raw_values(signoff, "RSIPromotionSignOffModeKind")
    assert set(modes.values()) == {
        "manual_signoff",
        "tier_a_bounded_auto_promote",
    }

    rollback = _source("AncestorRollbackView.swift")
    actions = _enum_raw_values(rollback, "RSIPromotionAction")
    assert set(actions.values()) == {"promote", "rollback"}

    watchdog = _source("WatchdogMonitorView.swift")
    outcomes = _enum_raw_values(watchdog, "RSIWatchdogOutcomeKind")
    assert set(outcomes.values()) == {item.value for item in WatchdogOutcome}
    directions = _enum_raw_values(watchdog, "RSIWatchdogDirectionKind")
    assert list(directions.values()) == [item.value for item in WatchdogDirection]

    search = _source("TierBCSearchView.swift")
    adapters = _enum_raw_values(search, "RSITierBCAdapterKind")
    assert set(adapters.values()) == {
        MutationTier.TIER_B.value,
        MutationTier.TIER_C.value,
    }


def test_every_view_has_voiceover_accessibility_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "Isolated" in source or "isolated" in source
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 1
    assert ".accessibilityHint(" in combined


def test_workbench_root_surfaces_registration_and_boundaries() -> None:
    root = _source("RSIPromotionWorkbenchView.swift")
    for token in (
        'owningTicket = "M9·2"',
        'disclosureLevel = "L4"',
        'apiVersion = "m9.2.rsi-promotion.v1"',
        'promotionService = "m5.3.AtomicProfilePointerService"',
        "singlePointerStore = true",
        "secondPointerStoreAllowed = false",
        "bypassM9GatesAllowed = false",
        "tierBAutoPromoteAllowed = false",
        "tierCAutoPromoteAllowed = false",
        "SignOffDiffReviewView(",
        "AncestorRollbackView(",
        "WatchdogMonitorView(",
        "TierBCSearchView(",
        "rsi.promotion.isolation-banner",
        "rsi.promotion.boundary-notice",
        "Tier B and Tier C always require manual user sign-off",
        "mutation after sign-off invalidates",
    ):
        assert token in root, f"RSIPromotionWorkbenchView missing {token}"


def test_signoff_view_surfaces_exact_diff_hashes_and_tier_boundary() -> None:
    source = _source("SignOffDiffReviewView.swift")
    for token in (
        "Reviewed sign-off",
        "Exact evaluated diff",
        "Exact artifact and evidence hashes",
        "Evaluated diff SHA-256",
        "Artifact SHA-256",
        "Tier A bounded auto-promote",
        "Tier B/C manual-only",
        "auto-promote is forbidden",
        "mutation after sign-off invalidates",
        "AtomicProfilePointerService performs the atomic CAS pointer swap",
        "Sign-off invalidated: payload, artifact or evaluation bundle mutated after sign-off.",
        "rsi.promotion.signoff.tier-badge",
        "rsi.promotion.signoff.diff",
        "rsi.promotion.signoff.artifact-hash",
        "rsi.promotion.signoff.invalidation",
        "rsi.promotion.signoff.approve",
        "rsi.promotion.signoff.reject",
        "exact evaluated diff and artifact hashes are bound to the review",
    ):
        assert token in source, f"SignOffDiffReviewView missing {token}"


def test_rollback_watchdog_and_search_views_surface_invariants() -> None:
    rollback = _source("AncestorRollbackView.swift")
    for token in (
        "Ancestor rollback",
        "expected_current_pointer",
        "CAS conflict",
        "One-click ancestor rollback",
        "lineage history preserved",
        "stale_expected_pointer_rejected",
        "Immutable lineage ancestors",
        "AtomicProfilePointerService",
        "rsi.promotion.rollback.cas-banner",
        "rsi.promotion.rollback.ancestor.",
        "rsi.promotion.rollback.one-click",
        "new monotonic pointer version",
    ):
        assert token in rollback, f"AncestorRollbackView missing {token}"

    watchdog = _source("WatchdogMonitorView.swift")
    for token in (
        "Predeclared measurement window",
        "min_samples",
        "baseline",
        "failure_threshold",
        "take_over_threshold",
        "Inconclusive",
        "insufficient samples",
        "append-only audit",
        "auto-revert",
        "CONFLICT_REVIEW_REQUIRED",
        "human review",
        "newer external update preserved",
        "no clobber",
        "backwards along lineage only",
        "never promotes forward",
        "one-click ancestor rollback",
        "Backwards along lineage only",
        "AtomicProfilePointerService CAS",
        "rsi.promotion.watchdog.window",
        "rsi.promotion.watchdog.inconclusive",
        "rsi.promotion.watchdog.timeline",
        "rsi.promotion.watchdog.conflict-banner",
        "rsi.promotion.watchdog.backwards-only",
        "rsi.promotion.watchdog.audit",
    ):
        assert token in watchdog, f"WatchdogMonitorView missing {token}"

    search = _source("TierBCSearchView.swift")
    for token in (
        "Tier A baseline must pass before search",
        "TierABaselineRequiredError",
        "candidate/generation/time/compute caps",
        "WeightArtifactManifest",
        "Exact SHA-256",
        "exact SHA-256",
        "Partial/incomplete checkpoint fails closed",
        "PartialCheckpointError",
        "Pareto archive",
        "primary_lift",
        "cost_or_latency",
        "anti_regression_margin",
        "multi-parent crossover",
        "CrossoverConflictError",
        "locked safety surfaces",
        "never silently merged",
        "Tier B and Tier C",
        "Manual user sign-off required",
        "rsi.promotion.search.baseline-gate",
        "rsi.promotion.search.pareto",
        "rsi.promotion.search.crossover-conflict",
        "rsi.promotion.search.partial-checkpoint",
        "rsi.promotion.search.hashes",
    ):
        assert token in search, f"TierBCSearchView missing {token}"
