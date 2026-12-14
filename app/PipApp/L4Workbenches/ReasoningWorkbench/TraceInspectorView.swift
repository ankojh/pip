// Exposed-text CoT inspector (M6·1).
//
// Isolated predict-only research view: shows strict provenance badges,
// raw-token availability, capability-gated unsupported-operation reasons and
// the causal-claim disclaimer. No live input.

import SwiftUI

public struct ReasoningTraceRow: Identifiable, Sendable {
    public let id: String
    public let stepId: String
    public let provenance: ReasoningProvenance
    public let text: String
    public let rawTokensStatus: String
    public let forcePrefillEnabled: Bool
    public let unsupportedReason: String?

    public init(
        id: String,
        stepId: String,
        provenance: ReasoningProvenance,
        text: String,
        rawTokensStatus: String,
        forcePrefillEnabled: Bool,
        unsupportedReason: String?
    ) {
        self.id = id
        self.stepId = stepId
        self.provenance = provenance
        self.text = text
        self.rawTokensStatus = rawTokensStatus
        self.forcePrefillEnabled = forcePrefillEnabled
        self.unsupportedReason = unsupportedReason
    }

    public var provenanceBadge: String { provenance.rawValue }
    public var rawTokensUnavailable: Bool { !provenance.rawTokensAvailable }
}

public struct TraceInspectorView: View {
    @State private var traces: [ReasoningTraceRow] = [
        ReasoningTraceRow(
            id: "trace-example",
            stepId: "step-1",
            provenance: .providerSummarized,
            text: "Provider summary text (raw scratchpad tokens unavailable).",
            rawTokensStatus: "unavailable",
            forcePrefillEnabled: false,
            unsupportedReason: "disabled: assistant_prefix_continuation probe not proven on this backend"
        )
    ]
    @State private var selectedTraceId: String = "trace-example"

    public init() {}

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Exposed-text CoT inspector")
                .font(.system(size: 14, weight: .semibold))
            Label(L4Isolation.badge, systemImage: "lock.shield")
                .font(.system(size: 10))
                .accessibilityIdentifier("reasoning.inspector.isolation")
            causalDisclaimer
            provenancePanel
            forcePrefillGatePanel
            traceList
        }
        .padding(12)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("reasoning.inspector.root")
        .accessibilityLabel(Text("Exposed-text CoT inspector. \(L4Isolation.badge)."))
        .accessibilityHint(Text("Inspect provenance labels, raw-token availability and capability gates."))
    }

    private var causalDisclaimer: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Causal claim scope: \(ReasoningClaim.causalScope)")
                .font(.system(size: 10, weight: .medium))
            Text(ReasoningClaim.disclaimer)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("reasoning.inspector.causal-disclaimer")
        .accessibilityLabel(Text("Causal claims are limited to the measured intervention on this model, input, and run; editing exposed text neither reveals nor proves hidden model reasoning."))
    }

    private var provenancePanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Provenance categories are strictly separated")
                .font(.system(size: 11, weight: .medium))
            ForEach(ReasoningProvenance.allCases) { item in
                HStack(spacing: 6) {
                    Text(item.rawValue)
                        .font(.system(size: 10, weight: .semibold))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(Capsule().fill(Color.accentColor.opacity(0.12)))
                    Text(item.label)
                        .font(.system(size: 10))
                        .foregroundStyle(.secondary)
                }
                .accessibilityIdentifier(item.accessibilityIdentifier)
                .accessibilityLabel(Text(item.label))
            }
            Text(ReasoningClaim.rawTokensUnavailable)
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.inspector.provider-summarized-notice")
        }
    }

    private var forcePrefillGatePanel: some View {
        VStack(alignment: .leading, spacing: 3) {
            Text("Capability gates")
                .font(.system(size: 11, weight: .medium))
            Text("Force-prefill requires M5·3 assistant_prefix_continuation; logit inspection requires raw_logits.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityIdentifier("reasoning.inspector.unsupported-reason")
            Text("Disabled operations always show a concrete reason such as: disabled: assistant_prefix_continuation probe status=unsupported.")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
        }
    }

    private var traceList: some View {
        VStack(alignment: .leading, spacing: 6) {
            ForEach(traces) { trace in
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 6) {
                        Text(trace.provenanceBadge)
                            .font(.system(size: 10, weight: .semibold))
                            .accessibilityIdentifier("reasoning.inspector.provenance-badge.\(trace.id)")
                        Text("Raw tokens: \(trace.rawTokensStatus)")
                            .font(.system(size: 10))
                            .foregroundStyle(.secondary)
                            .accessibilityIdentifier("reasoning.inspector.raw-tokens.\(trace.id)")
                        if trace.provenance == .providerSummarized {
                            Text("provider_summarized")
                                .font(.system(size: 9, weight: .bold))
                                .accessibilityIdentifier("reasoning.inspector.provider-summarized-badge")
                        }
                    }
                    Text(trace.text)
                        .font(.system(size: 11))
                        .fixedSize(horizontal: false, vertical: true)
                    if !trace.forcePrefillEnabled, let reason = trace.unsupportedReason {
                        Text(reason)
                            .font(.system(size: 10))
                            .foregroundStyle(.orange)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Button("Inspect trace") {
                        selectedTraceId = trace.id
                    }
                    .buttonStyle(.plain)
                    .keyboardShortcut("i", modifiers: [.command])
                    .accessibilityIdentifier("reasoning.inspector.select.\(trace.id)")
                    .accessibilityLabel(Text("Inspect trace \(trace.id)"))
                }
                .padding(8)
                .background(RoundedRectangle(cornerRadius: 8).fill(Color.secondary.opacity(0.08)))
            }
        }
    }
}

struct TraceInspectorView_Previews: PreviewProvider {
    static var previews: some View {
        TraceInspectorView()
    }
}
