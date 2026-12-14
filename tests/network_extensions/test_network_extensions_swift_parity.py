"""Static Swift parity/accessibility checks for M7·4 network extension views.

Swift/SwiftUI cannot be compiled on linux-x64, so these tests verify statically
checkable invariants: required files exist, public self-contained SwiftUI views
import only SwiftUI, enum raw values mirror Python contracts, accessibility
labels/identifiers and isolation badges are present, exact unavailable states and
gates are surfaced, no forbidden actuation/capture/AppKit token appears and the
M5·1 shell remains untouched. Native SwiftUI build/tests stay unverified here.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_workbenches.network_extensions import (
    DENSE_NOT_MOE_REASON,
    EXTENSION_KIND_ORDER,
    NO_COMPATIBLE_SAE_STATE,
    SCRATCH_ONLY_TOPOLOGY_BADGE,
    ScratchActivation,
)
from pip_workbenches.session.reference_backend import (
    BYTE_TOKENIZER,
    ChatMessage,
    ReferenceTransformer,
    ReferenceTransformerConfig,
    encode_chat,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NETWORK_ROOT = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "LLMWorkbench" / "NetworkExtensions"
)
SHELL_REGISTRY = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "Shell" / "L4TabRegistry.swift"
)

REQUIRED_FILES = {
    "NetworkExtensionsView.swift": "NetworkExtensionsView",
    "AssetRegistryView.swift": "AssetRegistryView",
    "SAEAndTunedLensView.swift": "SAEAndTunedLensView",
    "MoERouterView.swift": "MoERouterView",
    "FlowSurgeryView.swift": "FlowSurgeryView",
    "TopologySandboxView.swift": "TopologySandboxView",
}

ROOT_IDENTIFIERS = {
    "NetworkExtensionsView.swift": "network.extensions.root",
    "AssetRegistryView.swift": "network.registry.root",
    "SAEAndTunedLensView.swift": "network.sae-tuned.root",
    "MoERouterView.swift": "network.moe.root",
    "FlowSurgeryView.swift": "network.flow.root",
    "TopologySandboxView.swift": "network.topology.root",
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
    "AppKit",
    "NSColor",
    "NSHostingView",
    "URLSession",
    "WorkbenchPluginRegistry",
    "L4TabRegistry",
)


def _source(name: str) -> str:
    path = NETWORK_ROOT / name
    assert path.is_file(), f"missing M7·4 network extensions Swift file {path}"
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
        case_match = re.match(r"\s*case (\w+)(?: = \"([^\"]+)\")?\s*$", line)
        if case_match is None:
            continue
        cases[case_match.group(1)] = case_match.group(2) or case_match.group(1)
    assert cases, f"Swift enum {enum_name} declares no cases"
    return cases


def test_required_network_extension_views_exist_public_self_contained_swiftui() -> None:
    assert NETWORK_ROOT.is_dir()
    for name, view_name in REQUIRED_FILES.items():
        source = _source(name)
        assert f"public struct {view_name}: View" in source
        imports = set(
            re.findall(r"^import\s+([A-Za-z_][A-Za-z0-9_]*)$", source, re.MULTILINE)
        )
        assert imports == {"SwiftUI"}, f"{name} imports unexpected modules: {imports}"
        declarations = re.findall(
            r"^(?:public\s+|internal\s+|private\s+|fileprivate\s+)?"
            r"(?:final\s+)?(?:struct|class|enum|protocol|typealias|func|let|var)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)",
            source,
            re.MULTILINE,
        )
        assert declarations, f"{name} declares no Swift types"
        for reserved in (
            "struct MemoryView",
            "struct AgentWorkbenchView",
            "struct L4WorkbenchRootView",
            "struct L4WorkbenchShell",
            "struct CompareTabView",
            "struct L4WorkbenchRegistry",
        ):
            assert reserved not in source


def test_no_forbidden_actuation_capture_ipc_or_appkit_tokens_in_network_views() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "NSColor" not in source
        assert "URLSession" not in source
    shell = SHELL_REGISTRY.read_text(encoding="utf-8")
    assert "NetworkExtensionsView" not in shell
    assert "network_extensions" not in shell


def test_enum_raw_values_mirror_python_network_extension_contracts() -> None:
    root = _source("NetworkExtensionsView.swift")
    kinds = _enum_raw_values(root, "NetworkExtensionKind")
    assert list(kinds.values()) == [kind.value for kind in EXTENSION_KIND_ORDER]
    assert kinds["moeRouterGate"] == "moe_router_gate"
    assert kinds["moeExpertTopK"] == "moe_expert_topk"
    assert kinds["tunedLensProbe"] == "tuned_lens_probe"
    assert kinds["saeFeatureProbe"] == "sae_feature_probe"
    assert kinds["attentionMaskOverride"] == "attention_mask_override"
    assert kinds["layerSkip"] == "layer_skip"
    assert kinds["layerReorder"] == "layer_reorder"
    assert kinds["earlyExit"] == "early_exit"
    assert kinds["scratchTopology"] == "scratch_topology"

    activations = _enum_raw_values(root, "NetworkTopologyActivation")
    assert list(activations.values()) == [item.value for item in ScratchActivation]
    assert set(activations.values()) == {"gelu", "swiglu", "relu"}

    sections = _enum_raw_values(root, "NetworkExtensionsSection")
    assert set(sections.values()) == {
        "asset_registry",
        "sae_and_tuned_lens",
        "moe_router",
        "flow_surgery",
        "topology_sandbox",
    }
    assert 'public static let owningTicket = "M7·4"' in root
    assert 'public static let disclosureLevel = "L4"' in root
    assert 'public static let apiVersion = "m7.4.network-extensions.v1"' in root
    assert 'public enum NetworkExtensionsAPI' in root
    assert (
        'public static let saeUnavailableState = '
        '"Unavailable for this checkpoint — no compatible SAE asset"'
    ) in root
    assert f'public static let denseNotMoEReason = "{DENSE_NOT_MOE_REASON}"' in root
    assert f'public static let scratchOnlyBadge = "{SCRATCH_ONLY_TOPOLOGY_BADGE}"' in root
    assert (
        'public static let crossModelEquivalenceDisclaimer = '
        '"does not establish equivalence of hidden internals"'
    ) in root
    assert NO_COMPATIBLE_SAE_STATE == (
        "Unavailable for this checkpoint — no compatible SAE asset"
    )


def test_every_view_has_voiceover_labels_identifiers_focus_isolation_and_disclosure() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert (
            "Isolated predict-only research" in source
            or "isolated predict-only" in source.lower()
        )
        assert "NetworkCrossModelDisclosureBanner" in source
        assert "NetworkResourceControlView" in source
        assert "does not reveal" in source or "does not reveal" in _source(
            "NetworkExtensionsView.swift"
        )
        assert "hidden internals" in source or "hidden internals" in _source(
            "NetworkExtensionsView.swift"
        )
    combined = "\n".join(_all_sources().values())
    assert combined.count(".accessibilityIdentifier(") >= 40
    assert combined.count("L4Isolation.badge") >= 6
    assert "does not establish equivalence of hidden internals" in combined
    assert "Cross-model disclosure" in combined


def test_asset_registry_and_sae_tuned_lens_views_surface_exact_unavailable_states() -> None:
    registry = _source("AssetRegistryView.swift")
    for token in (
        "required_architecture",
        "required_assets",
        "version",
        "license",
        "provenance",
        "demonstrated_operation",
        "checkpoint_hash",
        "layer_index",
        "d_model",
        "asset_hash",
        "AssetCompatibilityError",
        "network.registry.entry.",
        "network.registry.reason.",
    ):
        assert token in registry, f"AssetRegistryView missing {token!r}"

    sae = _source("SAEAndTunedLensView.swift")
    for token in (
        "Unavailable for this checkpoint — no compatible SAE asset",
        "network.sae.unavailable-state",
        "TunedLensAsset",
        "explicit sandbox probe-training job",
        "M7·1 BaselineLogitLens is never silently relabeled",
        "baseline_logit_lens_substituted=false",
        "network.tuned-lens.require-asset",
        "network.tuned-lens.train-job",
        "network.sae.sparsity",
        "network.sae.ablate",
        "network.sae.clamp",
        "network.sae.restore",
        "network.sae.axes",
        "Batch",
        "dictionary",
    ):
        assert token in sae or token.lower() in sae.lower(), (
            f"SAEAndTunedLensView missing {token!r}"
        )


def test_moe_view_encodes_dense_vs_moe_gate_and_override_controls() -> None:
    moe = _source("MoERouterView.swift")
    for token in (
        DENSE_NOT_MOE_REASON,
        "network.moe.dense-gate",
        "dense model including the M5·3 dense reference transformer cannot claim MoE support",
        "deterministic_reference_moe",
        "router gate override",
        "Router gate override",
        "Force expert top-k",
        "Ablate expert",
        "Reset & verify baseline parity",
        "architecture_is_dense_not_moe",
        "network.moe.gate-override",
        "network.moe.force-topk",
        "network.moe.ablate-expert",
        "network.moe.reset",
        "load-balance entropy",
        (
            "Cross-model comparisons always name both models and disclaim "
            "equivalence of hidden internals."
        ),
    ):
        assert token in moe or token.lower() in moe.lower(), (
            f"MoERouterView missing {token!r}"
        )


def test_flow_and_topology_views_encode_surgery_sandbox_and_resource_controls() -> None:
    flow = _source("FlowSurgeryView.swift")
    for token in (
        "attention_mask_override",
        "layer_skip",
        "layer_reorder",
        "early_exit",
        "Custom causal / head attention-mask override",
        "Layer skip, layer reorder and early-exit projection",
        "CaptureBudget",
        "baseline restoration",
        "named axes",
        "cooperative cancellation",
        "network.flow.attention-mask",
        "network.flow.layer-skip",
        "network.flow.layer-reorder",
        "network.flow.early-exit",
        "network.flow.restoration",
        "network.flow.cancel",
    ):
        assert token in flow or token.lower() in flow.lower(), (
            f"FlowSurgeryView missing {token!r}"
        )

    topology = _source("TopologySandboxView.swift")
    for token in (
        "Scratch-only · newly reinitialized model",
        "network.topology.scratch-only-badge",
        "n_heads",
        "n_layers",
        "d_model",
        "d_ff",
        "GELU",
        "SwiGLU",
        "ReLU",
        "kv_head_ratio",
        "PretrainedTopologyEditForbiddenError",
        "not presented as reliable pretrained surgery",
        "zero residual files",
        "zero active profile mutations",
        "network.topology.create",
        "network.topology.discard",
        "network.topology.cancel",
        "network.topology.kv-ratio",
        "network.topology.activation",
    ):
        assert token in topology or token.lower() in topology.lower(), (
            f"TopologySandboxView missing {token!r}"
        )


def test_python_reference_contract_tokens_used_by_swift_stay_importable() -> None:
    backend = ReferenceTransformer(ReferenceTransformerConfig())
    assert backend.identity.checkpoint_hash
    encoding = encode_chat((ChatMessage(role="user", content="hello"),))
    assert encoding.token_ids
    assert BYTE_TOKENIZER.tokenizer_id
