"""Static Swift parity/accessibility checks for the M7·3 decoder views.

Swift/SwiftUI cannot be compiled on linux-x64, so these tests check the owned
source files, public view contracts, enum raw-value parity with Python, paper
citations/revisions, accessibility identifiers/labels, isolation badges,
forbidden native token absence and the required disclosures. Native SwiftUI
build/tests stay unverified on this host.
"""

from __future__ import annotations

import re
from pathlib import Path

from pip_workbenches.decoder import (
    KV_FEATURE_ORDER,
    MARGIN_DISCLAIMER,
    PIPELINE_STAGE_ORDER,
    ProtocolId,
    SpeculativeVerificationMode,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DECODER_ROOT = (
    REPO_ROOT / "app" / "PipApp" / "L4Workbenches" / "LLMWorkbench" / "Decoder"
)

REQUIRED_FILES = {
    "DecoderLabView.swift": "DecoderLabView",
    "LogitPipelineTraceView.swift": "LogitPipelineTraceView",
    "ProtocolGatePanelView.swift": "ProtocolGatePanelView",
    "SpeculativeDraftVerifyView.swift": "SpeculativeDraftVerifyView",
    "KVCacheLabView.swift": "KVCacheLabView",
}

ROOT_IDENTIFIERS = {
    "DecoderLabView.swift": "decoder.lab.root",
    "LogitPipelineTraceView.swift": "decoder.pipeline.root",
    "ProtocolGatePanelView.swift": "decoder.protocols.root",
    "SpeculativeDraftVerifyView.swift": "decoder.speculative.root",
    "KVCacheLabView.swift": "decoder.kv.root",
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
    "NSHostingView",
    "URLSession",
)


def _source(name: str) -> str:
    path = DECODER_ROOT / name
    assert path.is_file(), f"missing M7·3 decoder Swift file {path}"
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


def test_required_decoder_views_exist_public_self_contained_swiftui() -> None:
    assert DECODER_ROOT.is_dir()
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
        ):
            assert reserved not in source
        for symbol in (
            "struct DecoderLabView",
            "struct LogitPipelineTraceView",
            "struct ProtocolGatePanelView",
            "struct SpeculativeDraftVerifyView",
            "struct KVCacheLabView",
        ):
            if symbol.split()[1] == view_name:
                assert symbol in source


def test_no_forbidden_actuation_capture_ipc_or_appkit_tokens() -> None:
    for name, source in _all_sources().items():
        for token in FORBIDDEN_TOKENS:
            assert token not in source, f"{name} references forbidden token {token!r}"
        assert "AppKit" not in source
        assert "WorkbenchPluginRegistry" not in source
        assert "L4TabRegistry" not in source


def test_enum_raw_values_mirror_python_decoder_contracts() -> None:
    lab = _source("DecoderLabView.swift")
    sections = _enum_raw_values(lab, "DecoderLabSection")
    assert list(sections.values()) == ["pipeline", "protocols", "speculative", "kv"]
    assert "DecoderLabRegistration" in lab
    assert 'public static let owningTicket = "M7·3"' in lab
    assert 'public static let disclosureLevel = "L4"' in lab

    pipeline = _source("LogitPipelineTraceView.swift")
    stages = _enum_raw_values(pipeline, "DecoderPipelineStage")
    assert list(stages.values()) == list(PIPELINE_STAGE_ORDER)

    protocols = _source("ProtocolGatePanelView.swift")
    protocol_cases = _enum_raw_values(protocols, "DecoderProtocolID")
    assert list(protocol_cases.values()) == [item.value for item in ProtocolId]
    assert protocol_cases["cfgConstrained"] == "cfg_constrained"
    assert protocol_cases["classifierFreeGuidance"] == "classifier_free_guidance"
    assert protocol_cases["contrastiveDecoding"] == "contrastive_decoding"
    assert protocol_cases["speculativeDraftVerify"] == "speculative_draft_verify"

    speculative = _source("SpeculativeDraftVerifyView.swift")
    modes = _enum_raw_values(speculative, "SpeculativeVerificationMode")
    assert set(modes.values()) == {item.value for item in SpeculativeVerificationMode}

    kv = _source("KVCacheLabView.swift")
    features = _enum_raw_values(kv, "KVLabFeatureID")
    assert list(features.values()) == [item.value for item in KV_FEATURE_ORDER]


def test_every_view_has_voiceover_labels_identifiers_focus_and_isolation() -> None:
    for name, source in _all_sources().items():
        assert ".accessibilityIdentifier(" in source
        assert ".accessibilityLabel(" in source
        assert f'accessibilityIdentifier("{ROOT_IDENTIFIERS[name]}")' in source
        assert ".focusable(true)" in source
        assert "L4Isolation.badge" in source
        assert "isolated" in source.lower() or "Isolated" in source
    lab = _source("DecoderLabView.swift")
    assert 'accessibilityIdentifier("decoder.lab.isolation.banner")' in lab
    assert ".keyboardShortcut(" in lab
    combined = "\n".join(_all_sources().values())
    assert combined.count(".accessibilityIdentifier(") >= 25


def test_pipeline_view_encodes_ordered_stages_metrics_units_and_margin_notice() -> None:
    pipeline = _source("LogitPipelineTraceView.swift")
    for token in (
        "raw_logits",
        "logit_bias",
        "supported_grammar_mask",
        "sampling",
        "preMaskNats",
        "preMaskBits",
        "postMaskNats",
        "postMaskBits",
        "entropyNats",
        "entropyBits",
        "topKMargin",
        "tokenPosition",
        "vocabularyAxes",
        "traceBound",
        "Bounded capture",
        "raw tensors excluded",
        "raw logits excluded",
        "Truncated at max tokens",
        "EOS reached",
        "Failure:",
        "Final runtime schema validation",
        "Supported subset:",
        "unsupported",
        "decoder.pipeline.margin-disclaimer",
        "decoder.pipeline.runtime-validation",
        "decoder.pipeline.grammar-subset",
        "decoder.pipeline.bounded-capture",
        "decoder.pipeline.stage.",
    ):
        assert token in pipeline, f"LogitPipelineTraceView missing {token!r}"
    assert "not grounding certainty" in pipeline
    assert "DecoderLabRegistration.marginDisclaimer" in pipeline
    assert MARGIN_DISCLAIMER in _source("DecoderLabView.swift")


def test_protocol_gate_view_encodes_prerequisites_citations_revisions_and_reasons() -> None:
    protocols = _source("ProtocolGatePanelView.swift")
    for token in (
        "Willard & Louf, 2023",
        "Sanchez et al., 2023",
        "l_uncond + gamma * (l_cond - l_uncond)",
        "Li et al., 2023",
        "plausibility threshold alpha",
        "Leviathan, Kalman & Matias, 2023",
        "Chen et al., 2023",
        "Transformers assisted decoding",
        "m7.3.cfg-constrained.v1",
        "m7.3.cfg-guidance.v1",
        "m7.3.contrastive.v1",
        "m7.3.speculative-assisted.v1",
        "Paired conditional + unconditional prefix passes",
        "NOT an ordinary logit processor",
        "isLogitProcessor",
        "Prerequisites",
        "Citation:",
        "Implementation revision:",
        "Disabled",
        "required capability",
        "reasons.joined",
        "decoder.protocols.gate.",
        "decoder.protocols.citation.",
        "decoder.protocols.revision.",
        "decoder.protocols.speculative-not-processor",
    ):
        assert token in protocols, f"ProtocolGatePanelView missing {token!r}"


def test_speculative_view_encodes_compatibility_acceptance_and_full_cost() -> None:
    speculative = _source("SpeculativeDraftVerifyView.swift")
    for token in (
        "IncompatibleDraftTargetError",
        "draftVocabSize",
        "targetVocabSize",
        "tokenizerID",
        "Strict vocabulary/tokenizer compatibility verified",
        "min(1, p_target(x) / p_draft(x))",
        "normalize(max(0, p_target(x) - p_draft(x)))",
        "Greedy verification",
        "Lossless acceptance",
        "draftForwardSteps",
        "targetForwardSteps",
        "totalForwardSteps",
        "draftTokensProcessed",
        "targetTokensProcessed",
        "Total cost includes ALL draft AND target forward steps",
        "no speedup is assumed",
        "slower/null results are reported honestly",
        "slower",
        "null_unmeasured",
        "speedupStatus",
        "decoder.speculative.draft-identity",
        "decoder.speculative.target-identity",
        "decoder.speculative.compatibility",
        "decoder.speculative.acceptance-rule",
        "decoder.speculative.cost-draft",
        "decoder.speculative.cost-target",
        "decoder.speculative.cost-total",
        "decoder.speculative.slower-null-notice",
    ):
        assert token in speculative, f"SpeculativeDraftVerifyView missing {token!r}"


def test_kv_view_encodes_named_coordinates_quantization_sinks_parity_and_invalidation() -> None:
    kv = _source("KVCacheLabView.swift")
    for token in (
        "KVTensorCoordinate",
        "layer",
        "kv_head",
        "sequence_pos",
        "head_dim",
        "dtype",
        "shape",
        "axes",
        "byteSize",
        "TensorHandleStore",
        "kv_fork_edit",
        "Disabled",
        "Unsupported feature disabled with concrete reason",
        "per_token",
        "int8",
        "q = round(x / scale).clip(-127, 127); x_hat = q * scale",
        "maxAbsError",
        "rmse",
        "Xiao et al., 2024",
        "StreamingLLM",
        "sinkTokens",
        "recentWindow",
        "atol",
        "rtol",
        "declared dtype tolerance",
        "parity passed",
        "parity failed honestly",
        "M5·3 snapshot/restore",
        "StaleCacheBindingError",
        "decoder.kv.coordinate",
        "decoder.kv.tensor-metadata",
        "decoder.kv.tensor-axes",
        "decoder.kv.feature.",
        "decoder.kv.quantization-error",
        "decoder.kv.parity-cached",
        "decoder.kv.parity-quantized",
        "decoder.kv.sink-citation",
        "decoder.kv.restore-baseline",
        "decoder.kv.stale-invalidation",
        "decoder.kv.unsupported-reason",
    ):
        assert token in kv, f"KVCacheLabView missing {token!r}"
