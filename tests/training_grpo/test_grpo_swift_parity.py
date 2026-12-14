"""Static Swift parity/accessibility checks for the M8·3 L4 GRPO views.

Swift/SwiftUI cannot be compiled on linux-x64, so these checks prove the
statically inspectable invariants: required public self-contained SwiftUI views
exist, only SwiftUI is imported, no forbidden native actuation/capture/IPC token
is referenced, the pinned GRPO variant/axes/units/policies/degenerate-group
policy/KL absence and reward-hacking guard are surfaced, and every view carries
VoiceOver identifiers/labels with keyboard focus.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GRPO_ROOT = (
    REPO_ROOT
    / "app"
    / "PipApp"
    / "L4Workbenches"
    / "LLMWorkbench"
    / "TrainingLab"
    / "GRPO"
)

REQUIRED_FILES = {
    "GRPOLabView.swift": ("GRPOLabView", "training.grpo.root"),
    "GRPORolloutGroupView.swift": (
        "GRPORolloutGroupView",
        "training.grpo.rollout-group",
    ),
    "GRPOObjectiveCardView.swift": (
        "GRPOObjectiveCardView",
        "training.grpo.objective",
    ),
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
    "String(format:",
)


def _source(name: str) -> str:
    path = GRPO_ROOT / name
    assert path.is_file(), f"missing M8·3 GRPO Swift file {path}"
    return path.read_text(encoding="utf-8")


def _all_sources() -> dict[str, str]:
    return {name: _source(name) for name in REQUIRED_FILES}


def test_required_grpo_views_exist_public_self_contained_swiftui_only() -> None:
    assert GRPO_ROOT.is_dir()
    assert {path.name for path in GRPO_ROOT.glob("*.swift")} == set(REQUIRED_FILES)
    reserved = (
        "struct MemoryView",
        "struct CompareTabView",
        "struct AgentWorkbenchView",
        "struct L4WorkbenchRootView",
        "struct L4WorkbenchShell",
        "struct WeightsWorkbenchView",
        "struct TrainingLabView",
    )
    for name, (_view_name, root_id) in REQUIRED_FILES.items():
        source = _source(name)
        assert f"public struct {_view_name}: View" in source
        imports = set(
            re.findall(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)$", source, re.MULTILINE)
        )
        assert imports == {"SwiftUI"}, f"{name} imports unexpected modules: {imports}"
        declarations = re.findall(
            r"^(?:public\s+|internal\s+|private\s+|fileprivate\s+)?"
            r"(?:final\s+)?(?:struct|class|enum|protocol|typealias)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)",
            source,
            re.MULTILINE,
        )
        assert declarations, f"{name} declares no Swift types"
        assert all(item.startswith("GRPO") for item in declarations), (
            f"{name} declares non-GRPO-prefixed top-level type(s): "
            f"{sorted(set(declarations))}"
        )
        for item in reserved:
            assert item not in source
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert ".accessibilityHint(" in source
        assert ".focusable(true)" in source
        assert f'accessibilityIdentifier("{root_id}")' in source
        assert "L4Isolation.badge" in source
        assert "Synthetic" in source or "synthetic" in source


def test_no_forbidden_actuation_capture_or_native_import_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "PipActuator" not in source
        assert "ScreenCapture" not in source
        assert "NSPasteboard" not in source


def test_objective_card_surfaces_pinned_variant_axes_units_policies_kl_and_guard() -> None:
    objective = _source("GRPOObjectiveCardView.swift")
    for token in (
        "deepseekmath_grpo_group_relative_clip_v1",
        "DeepSeekMath",
        "A_i = (R_i - mean_G(R)) / (std_G(R) + eps)",
        "min(r_t*A_i, clip(r_t, 1-eps, 1+eps)*A_i)",
        "k3 = exp(log pi_ref - log pi_theta) - (log pi_ref - log pi_theta) - 1",
        'sequenceAxes: [String] = ["group", "seq"]',
        'maskAxes: [String] = ["group", "sequence"]',
        'tokenAxis: String = "vocab"',
        'units: [String] = ["reward_units", "nats"]',
        "oldPolicyIdentity",
        "currentPolicyIdentity",
        "referencePolicyIdentity",
        "old policy pi_old",
        "current policy pi_theta",
        "frozen reference policy pi_ref",
        "reference_updated_by_optimizer=false",
        "Degenerate group policy",
        "skip_update",
        "training.grpo.objective.degenerate-policy-badge",
        "kl_estimator",
        "schulman_k3_nats",
        "kl_coef=0: frozen-reference KL penalty is absent",
        "training.grpo.objective.kl-estimator",
        "training.grpo.objective.kl-absent-reason",
        "Reward-hacking guard",
        "proxy or editable reward",
        "independent synthetic-world evaluator",
        "pip_eval.independent_evaluator",
        "training.grpo.objective.reward-hacking-notice",
        "Synthetic-only reward worlds",
        "training.grpo.objective.synthetic-only-badge",
        "training.grpo.objective.axes-units",
        "training.grpo.objective.variant",
        "training.grpo.objective.old-policy",
        "training.grpo.objective.current-policy",
        "training.grpo.objective.reference-policy",
    ):
        assert token in objective, f"GRPOObjectiveCardView missing {token}"


def test_rollout_group_view_surfaces_all_statuses_masks_advantages_and_guard() -> None:
    group = _source("GRPORolloutGroupView.swift")
    for token in (
        "GRPORolloutSampleSnapshot",
        "GRPORolloutGroupSnapshot",
        "completed",
        "failed",
        "timeout",
        "empty",
        "Failed (preserved)",
        "Timeout (preserved)",
        "Empty (preserved)",
        "denominatorLabel",
        "Failed, timed-out and empty rollouts are never dropped",
        "training.grpo.rollout-group.denominator",
        "group-relative advantages",
        "A_i=[",
        "maskSummary",
        "old_logprob_sum",
        "reward_units",
        "nats",
        "degeneratePolicy",
        "skip_update",
        "training.grpo.rollout-group.degenerate-policy-badge",
        "training.grpo.rollout-group.kl-absent",
        "training.grpo.rollout-group.reward-hacking-notice",
        "Independent synthetic-world evaluator is authoritative",
        "Zero live desktop handles",
        "sequence axes",
        "mask axes",
        "rollout tokens=",
        'status: "timeout"',
        'status: "empty"',
    ):
        assert token in group, f"GRPORolloutGroupView missing {token}"


def test_lab_view_surfaces_registration_caps_controls_and_composition() -> None:
    lab = _source("GRPOLabView.swift")
    for token in (
        'owningTicket = "M8·3"',
        'disclosureLevel = "L4"',
        'methodID = "grpo"',
        'apiVersion = "m8.3.training.grpo.v1"',
        'variantID = "deepseekmath_grpo_group_relative_clip_v1"',
        "syntheticRewardWorldsOnly = true",
        "liveDesktopHandlesAllowed = false",
        "baseWeightsImmutable = true",
        "quantizedBackwardEnabled = false",
        '"pip_eval.independent_evaluator"',
        'defaultDegeneratePolicy = "skip_update"',
        "kl_coef=0: frozen-reference KL penalty is absent",
        "maxRolloutTokensPerJob",
        "maxSteps",
        "maxWallSeconds",
        "maxPeakMemoryBytes",
        "maxDiskBytes",
        "rollout_tokens=",
        "baseSHA256",
        "referenceSHA256",
        "currentSHA256",
        "GRPOObjectiveCardView(",
        "GRPORolloutGroupView(",
        "ForEach(groups)",
        "training.grpo.root",
        "training.grpo.isolation-badge",
        "training.grpo.isolation-banner",
        "training.grpo.synthetic-only-badge",
        "training.grpo.budget",
        "training.grpo.base-sha",
        "training.grpo.reference-sha",
        "training.grpo.current-sha",
        "training.grpo.groups",
        "training.grpo.run",
        "training.grpo.pause",
        "training.grpo.stop",
        "training.grpo.resume",
        "Isolated predict-only GRPO",
        "immutable base and frozen reference weights",
        "Synthetic-only",
        "Reward endpoints expose only allowed training/validation synthetic-world feedback",
    ):
        assert token in lab, f"GRPOLabView missing {token}"
    assert lab.count(".keyboardShortcut(") >= 4
