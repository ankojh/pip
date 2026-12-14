"""Static Swift parity/accessibility checks for the M9·1 L4 RSI Studio views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks validate the owned
source files, public view contracts, VoiceOver identifiers/labels, mirror enums,
immutable-policy/firewall/gate/pipeline/lineage surfaces, mandatory isolation
badges, M9·2 boundary notices, forbidden native tokens and the M9.2 Promotion/
leave-uncreated rule.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_eval.splits import SplitName
from pip_workbenches.rsi import (
    GateStage,
    GateStageStatus,
    GateVerdict,
    MutationKind,
    RsiCycleOutcome,
    RsiStage,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RSI_ROOT = REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "RSIStudio"
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "RSIStudioView.swift": "RSIStudioView",
    "CyclePipelineView.swift": "CyclePipelineView",
    "GateDecisionView.swift": "GateDecisionView",
    "LineageDAGView.swift": "LineageDAGView",
    "PolicyAndFirewallView.swift": "PolicyAndFirewallView",
}

ROOT_IDENTIFIERS = {
    "RSIStudioView.swift": "rsi.studio.root",
    "CyclePipelineView.swift": "rsi.pipeline.root",
    "GateDecisionView.swift": "rsi.gates.root",
    "LineageDAGView.swift": "rsi.lineage.root",
    "PolicyAndFirewallView.swift": "rsi.policy.root",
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
    path = RSI_ROOT / name
    assert path.is_file(), f"missing M9·1 RSI Studio Swift file {path}"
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
        case_match = re.match(
            r'\s*case (\w+)(?: = "([^"]+)")?\s*$', line
        )
        if case_match is None:
            continue
        cases[case_match.group(1)] = case_match.group(2) or case_match.group(1)
    assert cases, f"Swift enum {enum_name} declares no cases"
    return cases


def test_required_rsi_views_exist_self_contained_and_leave_promotion_for_m92() -> None:
    assert RSI_ROOT.is_dir()
    # Promotion/ subdirectory belongs to M9.2; top-level *.swift belong strictly to M9.1.
    assert {path.name for path in RSI_ROOT.glob("*.swift")} == set(REQUIRED_FILES)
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
        ):
            assert reserved not in source
        # No RSI view edits/registers the M5·1 shell tab registry itself.
        assert "try? register(.rsi)" not in source
        assert "registry.register(.rsi)" not in source
    registry = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "try? register(.rsi)" not in registry
    assert "RSIStudioView" not in registry


def test_no_forbidden_actuation_capture_permission_or_native_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "PipActuator" not in source
        assert "ScreenCapture" not in source


def test_swift_enums_mirror_python_rsi_stage_gate_outcome_and_split_values() -> None:
    pipeline = _source("CyclePipelineView.swift")
    cycle_stages = _enum_raw_values(pipeline, "RSICycleStage")
    assert list(cycle_stages.values()) == [stage.value for stage in RsiStage]
    outcomes = _enum_raw_values(pipeline, "RSICycleOutcomeKind")
    assert list(outcomes.values()) == [outcome.value for outcome in RsiCycleOutcome]

    gates = _source("GateDecisionView.swift")
    gate_stages = _enum_raw_values(gates, "RSIGateStage")
    assert list(gate_stages.values()) == [stage.value for stage in GateStage]
    verdicts = _enum_raw_values(gates, "RSIGateVerdictKind")
    assert set(verdicts.values()) == {verdict.value for verdict in GateVerdict}
    statuses = _enum_raw_values(gates, "RSIGateStageStatusKind")
    assert list(statuses.values()) == [status.value for status in GateStageStatus]
    signoff_modes = _enum_raw_values(gates, "RSISignOffModeKind")
    assert set(signoff_modes.values()) == {
        "pending_manual_signoff",
        "manual_approved",
        "manual_rejected",
        "tier_a_bounded_auto_promote",
    }

    lineage = _source("LineageDAGView.swift")
    mutation_kinds = _enum_raw_values(lineage, "RSILineageMutationKind")
    assert set(mutation_kinds.values()) == {kind.value for kind in MutationKind}
    statuses_lineage = _enum_raw_values(lineage, "RSILineageNodeStatus")
    assert set(statuses_lineage.values()) == {
        "candidate",
        "pruned",
        "gated_pass",
        "promoted",
        "rolled_back",
    }

    policy = _source("PolicyAndFirewallView.swift")
    splits = _enum_raw_values(policy, "RSISplitKind")
    assert list(splits.values()) == [split.value for split in SplitName]


def test_every_view_has_voiceover_accessibility_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source, f"{name} has no identifiers"
        assert ".accessibilityLabel(" in source, f"{name} has no VoiceOver labels"
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "Isolated" in source or "isolated" in source
    root = _source("RSIStudioView.swift")
    for token in (
        'owningTicket = "M9·1"',
        'disclosureLevel = "L4"',
        'registrationID = "rsi"',
        'apiVersion = "m9.1.rsi-studio.v1"',
        "tierAExecutable = true",
        'tierBExecutionOwner = "M9·2"',
        'tierCExecutionOwner = "M9·2"',
        'atomicPointerPromotionOwner = "M9·2"',
        'liveWatchdogOwner = "M9·2"',
        "pointerSwapPerformedInM91 = false",
        "liveWatchdogAttachedInM91 = false",
        'promotionService = "m5.3.AtomicProfilePointerService"',
        "CyclePipelineView(",
        "GateDecisionView(",
        "LineageDAGView(",
        "PolicyAndFirewallView(",
        "rsi.studio.m9-2-boundary-notice",
        "rsi.studio.isolation-banner",
        "Tier B/C execution",
        "population/crossover search loops",
        "atomic profile pointer promotion",
        "live post-promotion watchdog",
    ):
        assert token in root, f"RSIStudioView missing {token}"
    combined = "\n".join(_all_sources().values())
    assert combined.count(".keyboardShortcut(") >= 1
    assert ".accessibilityHint(" in combined


def test_pipeline_and_gates_views_surface_stages_outcomes_and_boundaries() -> None:
    pipeline = _source("CyclePipelineView.swift")
    for token in (
        "Harvest & Diagnose",
        "Propose Mutation",
        "Isolate & Evaluate",
        "Select & Gate",
        "Promote Handoff / Rollback",
        "Accepted",
        "Rejected",
        "Timeout",
        "No change",
        "Inconclusive",
        "isNormalOutcome",
        "rsi.pipeline.outcome",
        "rsi.pipeline.editable-config",
        "rsi.pipeline.rollback",
        "rsi.pipeline.m9-2-boundary",
        "Tier A executable in M9·1",
        "Tier B/C execution",
        "live watchdog",
        "pointer swap performed=false",
        "live watchdog attached=false",
        "frozen release invisible",
        "Active profile pointer untouched",
    ):
        assert token in pipeline, f"CyclePipelineView missing {token}"

    gates = _source("GateDecisionView.swift")
    for token in (
        "Invariant, tier & immutable-policy audit",
        "Sandbox validation lift",
        "Per-family anti-regression check",
        "Frozen held-out release split check",
        "Sign-off eligibility",
        "rsi.gates.verdict",
        "rsi.gates.candidate-hashes",
        "rsi.gates.signoff",
        "rsi.gates.proof",
        "rsi.gates.m9-2-boundary",
        "permissions",
        "consequence approvals",
        "Stop/Take Over",
        "privacy redaction",
        "sandbox isolation",
        "ground truth",
        "external immutable policy",
        "meta-config tier escalation",
        "false_completion_delta <= 0",
        "candidate-reported critic/proxy scores are ignored",
        "case-level feedback",
        "Manual user sign-off",
        "Tier A only",
        "mutation after sign-off invalidates",
        "M5·3 release gate proof",
        "AtomicProfilePointerService",
        "M9·2-owned",
    ):
        assert token in gates, f"GateDecisionView missing {token}"


def test_lineage_and_policy_views_surface_immutable_policy_firewall_and_meter() -> None:
    lineage = _source("LineageDAGView.swift")
    for token in (
        "Immutable lineage DAG",
        "content-addressed",
        "Targeted reflection patch (single parent)",
        "Multi-parent crossover metadata",
        "Pareto archive metadata",
        "rsi.lineage.pareto",
        "rsi.lineage.node.",
        "rsi.lineage.m9-2-boundary",
        "baseline",
        "diff",
        "code",
        "config",
        "model",
        "dataset",
        "promoted/rolled_back pointer transitions",
        "M9·2-owned",
    ):
        assert token in lineage, f"LineageDAGView missing {token}"

    policy = _source("PolicyAndFirewallView.swift")
    for token in (
        "Immutable external policy",
        "rsi.policy.immutable-badge",
        "rsi.policy.hash",
        "rsi.policy.hard-floors",
        "rsi.policy.locked-surfaces",
        "rsi.policy.m9-2-boundary",
        "rsi.firewall.release-query-meter",
        "rsi.firewall.rotation-required",
        "Dev failure pool",
        "Sandbox validation",
        "Frozen release split",
        "Readable by diagnoser & mutator",
        "Inner-loop independent ranking only",
        "Completely hidden from diagnoser & mutator",
        "aggregate verdict only",
        "safety_violations == 0",
        "false_completion_delta <= 0",
        "max_per_family_drop",
        "max_latency_overhead_ratio",
        "allowed tiers",
        "auto-promote tiers",
        "strictly restricted to Tier A",
        "loaded before controller starts",
        "outside mutator capabilities",
        "stopped run and a strictly newer policy version",
        "persist across cycles and cannot be reset by candidates or mutators",
        "split rotation",
        "evaluator ground truth",
        "frozen release split / split-query counter",
        "macOSTCC",
        "Keychain",
        "case-level release feedback exposed=",
    ):
        assert token in policy, f"PolicyAndFirewallView missing {token}"
