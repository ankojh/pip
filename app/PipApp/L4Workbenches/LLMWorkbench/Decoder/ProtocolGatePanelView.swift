// Operation-gated decoding protocol panel (M7·3).
//
// Mirrors the Python ProtocolId values and ProtocolSpec citations/revisions.
// Each protocol has distinct prerequisites; disabled gates show a concrete
// reason instead of silently ignoring unsupported requirements. Speculative
// draft/verify is explicitly not an ordinary logit processor.
//
// P3·1: `ProtocolGatePanelModel(liveProbe:)` derives every gate from the live
// backend probe returned by `/v1/labs/decoder/trace`, and the panel lists the
// probe flags (raw logits, constrained logits, KV Cache Edit, Speculative
// Draft/Verify) with their concrete unsupported reasons.

import SwiftUI

public enum DecoderProtocolID: String, CaseIterable, Identifiable, Codable, Sendable {
    case cfgConstrained = "cfg_constrained"
    case classifierFreeGuidance = "classifier_free_guidance"
    case contrastiveDecoding = "contrastive_decoding"
    case speculativeDraftVerify = "speculative_draft_verify"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .cfgConstrained: return "CFG / structured constrained decoding"
        case .classifierFreeGuidance: return "Classifier-free guidance (CFG)"
        case .contrastiveDecoding: return "Contrastive decoding"
        case .speculativeDraftVerify: return "Speculative draft / verify"
        }
    }

    public var citation: String {
        switch self {
        case .cfgConstrained:
            return "Willard & Louf, 2023, Efficient Guided Generation for LLMs; Geng et al., 2023, Grammar-Constrained Decoding"
        case .classifierFreeGuidance:
            return "Sanchez et al., 2023 — l_cfg = l_uncond + gamma * (l_cond - l_uncond)"
        case .contrastiveDecoding:
            return "Li et al., 2023 — Contrastive Decoding (expert vs amateur, plausibility constraint alpha)"
        case .speculativeDraftVerify:
            return "Leviathan, Kalman & Matias, 2023; Chen et al., 2023; Hugging Face Transformers assisted decoding documentation"
        }
    }

    public var implementationRevision: String {
        switch self {
        case .cfgConstrained: return "m7.3.cfg-constrained.v1"
        case .classifierFreeGuidance: return "m7.3.cfg-guidance.v1"
        case .contrastiveDecoding: return "m7.3.contrastive.v1"
        case .speculativeDraftVerify: return "m7.3.speculative-assisted.v1"
        }
    }

    public var formula: String {
        switch self {
        case .cfgConstrained:
            return "allowed_t = grammar_prefix_mask(prefix_bytes); logits[disallowed] = -inf"
        case .classifierFreeGuidance:
            return "l_cfg = l_uncond + gamma * (l_cond - l_uncond)"
        case .contrastiveDecoding:
            return "logits_cd = log p_expert - beta * log p_amateur where p_expert >= alpha * p_amateur"
        case .speculativeDraftVerify:
            return "accept(x) = min(1, p_target(x) / p_draft(x)); residual = normalize(max(0, p_target - p_draft))"
        }
    }

    public var prerequisites: [String] {
        switch self {
        case .cfgConstrained:
            return [
                "Supported grammar schema within the finite JSON literal subset",
                "constrained_logits and raw_logits capability probes demonstrated",
                "Incremental mask plus final runtime schema validation"
            ]
        case .classifierFreeGuidance:
            return [
                "Paired conditional + unconditional prefix passes",
                "Same pinned model identity and vocabulary for both passes",
                "Finite non-negative guidance scale gamma"
            ]
        case .contrastiveDecoding:
            return [
                "Pinned expert and amateur model identities",
                "Compatible vocabulary size, tokenizer and chat template",
                "Finite plausibility threshold alpha in (0, 1]",
                "Distinct expert and amateur checkpoints"
            ]
        case .speculativeDraftVerify:
            return [
                "NOT an ordinary logit processor: paired draft and target models",
                "Pinned draft and target ResearchModelIdentity values",
                "Strict identical vocabulary, tokenizer and chat template",
                "Lossless or greedy verification mode and full draft+target cost accounting"
            ]
        }
    }

    public var isLogitProcessor: Bool {
        self != .speculativeDraftVerify
    }

    public var requiresSecondaryModel: Bool {
        self == .contrastiveDecoding || self == .speculativeDraftVerify
    }

    public var usesPairedPasses: Bool {
        self == .classifierFreeGuidance || self == .speculativeDraftVerify
    }

    public var accessibilityIdentifier: String {
        "decoder.protocols.item.\(rawValue)"
    }
}

public struct DecoderProtocolGateStatus: Identifiable, Equatable, Sendable {
    public let protocolID: DecoderProtocolID
    public let enabled: Bool
    public let reasons: [String]
    public let backendID: String

    public var id: String { protocolID.rawValue }

    public init(
        protocolID: DecoderProtocolID,
        enabled: Bool,
        reasons: [String],
        backendID: String = "reference_transformer_numpy"
    ) {
        self.protocolID = protocolID
        self.enabled = enabled
        self.reasons = reasons
        self.backendID = backendID
    }
}

public struct ProtocolGatePanelModel: Equatable, Sendable {
    public let gates: [DecoderProtocolGateStatus]
    public let capabilitiesProven: Bool
    /// Live backend probe flags (nil = sample fixture, nothing probed).
    public let liveProbe: LabDecoderProbe?
    public let provenanceLabel: String

    public init(
        gates: [DecoderProtocolGateStatus] = ProtocolGatePanelModel.sampleGates(),
        capabilitiesProven: Bool = true
    ) {
        self.gates = gates
        self.capabilitiesProven = capabilitiesProven
        self.liveProbe = nil
        self.provenanceLabel = "Sample Fixture"
    }

    /// Gates derived honestly from a live backend probe.
    public init(liveProbe probe: LabDecoderProbe, provenanceLabel: String) {
        self.liveProbe = probe
        self.provenanceLabel = provenanceLabel
        self.capabilitiesProven = probe.rawLogits.demonstrated
        self.gates = ProtocolGatePanelModel.liveGates(probe)
    }

    public static func liveGates(_ probe: LabDecoderProbe) -> [DecoderProtocolGateStatus] {
        let backend = probe.backend
        let constrained = probe.rawLogits.supported && probe.constrainedLogits.supported
        let constrainedReason: String
        if !constrained {
            constrainedReason = "required capability 'constrained_logits' is not supported on backend '\(backend)': \(probe.constrainedLogits.reason ?? "not reported")"
        } else if probe.constrainedLogits.demonstrated {
            constrainedReason = "raw_logits and constrained_logits demonstrated on live backend '\(backend)' (JSON grammar mask ran this trace)"
        } else {
            constrainedReason = "raw_logits demonstrated on live backend '\(backend)'; enable the JSON grammar stage to demonstrate constrained_logits"
        }
        return [
            DecoderProtocolGateStatus(
                protocolID: .cfgConstrained,
                enabled: constrained,
                reasons: [constrainedReason],
                backendID: backend
            ),
            DecoderProtocolGateStatus(
                protocolID: .classifierFreeGuidance,
                enabled: false,
                reasons: [
                    "required capability 'paired conditional + unconditional passes' is not wired on the live decoder path of backend '\(backend)'"
                ],
                backendID: backend
            ),
            DecoderProtocolGateStatus(
                protocolID: .contrastiveDecoding,
                enabled: false,
                reasons: [
                    "required capability 'secondary amateur model' is not available: backend '\(backend)' loads one pinned checkpoint"
                ],
                backendID: backend
            ),
            DecoderProtocolGateStatus(
                protocolID: .speculativeDraftVerify,
                enabled: probe.speculativeDraftVerify.supported,
                reasons: [
                    probe.speculativeDraftVerify.reason ?? "pinned draft model identity (secondary_identity) is missing",
                    "speculative_draft_verify is not an ordinary logit processor"
                ],
                backendID: backend
            )
        ]
    }

    public static func sampleGates() -> [DecoderProtocolGateStatus] {
        [
            DecoderProtocolGateStatus(
                protocolID: .cfgConstrained,
                enabled: true,
                reasons: ["raw_logits and constrained_logits probes demonstrated; supported grammar schema supplied"]
            ),
            DecoderProtocolGateStatus(
                protocolID: .classifierFreeGuidance,
                enabled: true,
                reasons: ["paired conditional and unconditional prefix passes supplied for one pinned model"]
            ),
            DecoderProtocolGateStatus(
                protocolID: .contrastiveDecoding,
                enabled: false,
                reasons: ["required capability 'raw_logits' is not demonstrated on backend 'open_weight_local_torch_transformers': no local open-weight checkpoint configured"]
            ),
            DecoderProtocolGateStatus(
                protocolID: .speculativeDraftVerify,
                enabled: false,
                reasons: [
                    "pinned draft model identity (secondary_identity) is missing",
                    "speculative_draft_verify is not an ordinary logit processor"
                ]
            )
        ]
    }
}

public struct ProtocolGatePanelView: View {
    public let model: ProtocolGatePanelModel
    @State private var selectedProtocol: DecoderProtocolID

    public init(
        model: ProtocolGatePanelModel = ProtocolGatePanelModel(),
        initialProtocol: DecoderProtocolID = .cfgConstrained
    ) {
        self.model = model
        _selectedProtocol = State(initialValue: initialProtocol)
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                header
                liveProbeSection
                protocolPicker
                if let gate = model.gates.first(where: { $0.protocolID == selectedProtocol }) {
                    gateDetail(gate)
                }
                protocolDetail(selectedProtocol)
                nonLogitProcessorNotice
            }
            .padding(.vertical, 4)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.protocols.root")
        .accessibilityLabel(
            Text("Operation-gated decoding protocols. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Choose a protocol to inspect prerequisites, citation, revision and disabled reasons.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text("Operation-gated protocols")
                .font(.system(size: 15, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
            Spacer()
            Text("distinct prerequisites · separate plugins")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
        }
    }

    private var protocolPicker: some View {
        HStack(spacing: 6) {
            ForEach(DecoderProtocolID.allCases) { protocolID in
                Button {
                    selectedProtocol = protocolID
                } label: {
                    Text(protocolID.rawValue)
                        .font(.system(size: 10, weight: .medium, design: .monospaced))
                        .padding(.horizontal, 8)
                        .padding(.vertical, 4)
                        .background(
                            Capsule().fill(
                                selectedProtocol == protocolID
                                    ? Color.accentColor.opacity(0.16)
                                    : Color.secondary.opacity(0.08)
                            )
                        )
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(protocolID.accessibilityIdentifier)
                .accessibilityLabel(Text(protocolID.title))
                .accessibilityAddTraits(selectedProtocol == protocolID ? [.isSelected] : [])
            }
            Spacer(minLength: 0)
        }
    }

    private func gateDetail(_ gate: DecoderProtocolGateStatus) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Text(gate.enabled ? "Enabled" : "Disabled")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(gate.enabled ? Color.green : Color.orange)
                Text("backend: \(gate.backendID)")
                    .font(.system(size: 10, design: .monospaced))
                    .foregroundStyle(.secondary)
            }
            ForEach(gate.reasons, id: \.self) { reason in
                Text(reason)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("decoder.protocols.gate.\(gate.protocolID.rawValue)")
        .accessibilityLabel(
            Text(gate.enabled ? "\(gate.protocolID.title) enabled" : "\(gate.protocolID.title) disabled: \(gate.reasons.joined(separator: "; "))")
        )
    }

    private func protocolDetail(_ protocolID: DecoderProtocolID) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(protocolID.title)
                .font(.system(size: 13, weight: .semibold))
            Text("Citation: \(protocolID.citation)")
                .font(.system(size: 10))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("decoder.protocols.citation.\(protocolID.rawValue)")
            Text("Implementation revision: \(protocolID.implementationRevision)")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.protocols.revision.\(protocolID.rawValue)")
            Text(protocolID.formula)
                .font(.system(size: 10, design: .monospaced))
                .padding(6)
                .background(RoundedRectangle(cornerRadius: 5).fill(Color.secondary.opacity(0.08)))
                .accessibilityIdentifier("decoder.protocols.formula.\(protocolID.rawValue)")
            Text("Prerequisites")
                .font(.system(size: 11, weight: .semibold))
            ForEach(protocolID.prerequisites, id: \.self) { item in
                Text("• \(item)")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Text("Is ordinary logit processor: \(protocolID.isLogitProcessor ? "yes" : "no") · paired passes: \(protocolID.usesPairedPasses ? "yes" : "no") · secondary model required: \(protocolID.requiresSecondaryModel ? "yes" : "no")")
                .font(.system(size: 10, design: .monospaced))
                .accessibilityIdentifier("decoder.protocols.properties.\(protocolID.rawValue)")
        }
    }

    /// Live backend probe flags (KV Cache Edit, Speculative Draft/Verify, ...).
    private var liveProbeSection: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 8) {
                Text("Live backend probe")
                    .font(.system(size: 12, weight: .semibold))
                Text(model.provenanceLabel)
                    .font(.system(size: 10, weight: .semibold))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 1)
                    .background(Capsule().fill(Color.secondary.opacity(0.12)))
                    .accessibilityIdentifier("decoder.protocols.probe.provenance")
            }
            if let probe = model.liveProbe {
                probeRow("raw_logits", "Raw logits", probe.rawLogits)
                probeRow("constrained_logits", "Constrained logits (JSON grammar)", probe.constrainedLogits)
                probeRow("token_logprobs", "Per-token logprobs", probe.tokenLogprobs)
                probeRow("kv_cache_edit", "KV Cache Edit", probe.kvCacheEdit)
                probeRow("speculative_draft_verify", "Speculative Draft/Verify", probe.speculativeDraftVerify)
            } else {
                Text("Sample fixture: no live backend has been probed. Run a live decoder trace (Logit pipeline tab) to read real capability flags; KV Cache Edit and Speculative Draft/Verify stay marked unverified until then.")
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityIdentifier("decoder.protocols.probe.sample")
            }
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 6).fill(Color.secondary.opacity(0.06)))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.protocols.probe")
    }

    private func probeRow(_ key: String, _ title: String, _ flag: LabDecoderCapabilityFlag) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            HStack(spacing: 6) {
                Text(title)
                    .font(.system(size: 11, weight: .medium))
                Text(flag.supported ? (flag.demonstrated ? "Supported · demonstrated" : "Supported") : "Unsupported")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(flag.supported ? Color.green : Color.orange)
            }
            if let reason = flag.reason ?? flag.detail {
                Text(reason)
                    .font(.system(size: 10))
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("decoder.protocols.probe.\(key)")
        .accessibilityLabel(
            Text("\(title): \(flag.supported ? "supported" : "unsupported"). \(flag.reason ?? flag.detail ?? "")")
        )
    }

    private var nonLogitProcessorNotice: some View {
        Label(
            "Speculative draft/verify is NOT an ordinary logit processor: it runs pinned draft proposals and target verification with all draft AND target forward steps counted.",
            systemImage: "info.circle"
        )
        .font(.system(size: 10))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("decoder.protocols.speculative-not-processor")
        .accessibilityLabel(Text("Speculative draft verify is not an ordinary logit processor."))
    }
}

struct ProtocolGatePanelView_Previews: PreviewProvider {
    static var previews: some View {
        ProtocolGatePanelView()
    }
}
