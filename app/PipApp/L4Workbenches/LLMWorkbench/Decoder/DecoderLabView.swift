// L4 Decoder & KV Lab container (M7·3).
//
// Self-contained SwiftUI view for the deterministic ordered decoder pipeline,
// operation-gated protocol plugins (grammar/CFG, CFG guidance, contrastive,
// speculative draft/verify) and the KV cache inspection/editing lab. Every
// surface is predict-only and isolated from the live desktop; raw tensors never
// cross into the view layer.
//
// P3·1: when a Labs transport is attached (chat window Labs pane or the L4
// window), the pipeline tab runs live `/v1/labs/decoder/trace` traces through
// `PipDecoderLabStore` and the protocol gates read the live backend probe.
// Without a transport the M7·3 sample fixtures are shown, labeled as samples.

import SwiftUI

public enum DecoderLabSection: String, CaseIterable, Identifiable, Sendable {
    case pipeline
    case protocols
    case speculative
    case kv

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .pipeline: return "Logit pipeline"
        case .protocols: return "Protocol gates"
        case .speculative: return "Draft / verify"
        case .kv: return "KV cache lab"
        }
    }

    public var symbolName: String {
        switch self {
        case .pipeline: return "list.number"
        case .protocols: return "checkmark.shield"
        case .speculative: return "arrow.triangle.branch"
        case .kv: return "square.stack.3d.up"
        }
    }

    public var accessibilityIdentifier: String {
        "decoder.lab.tab.\(rawValue)"
    }
}

/// M7·3 ownership and disclosure constants for the LLM workbench decoder views.
public enum DecoderLabRegistration {
    public static let owningTicket = "M7·3"
    public static let disclosureLevel = "L4"
    public static let registrationID = "llm.decoder.kv-lab"
    public static let apiVersion = "m7.3.decoder-lab.v1"
    public static let marginDisclaimer =
        "Token-probability/top-k margin measures model preference only and is not grounding certainty, truth, action safety, or permission evidence."
}

/// Root L4 Decoder & KV Lab surface.
public struct DecoderLabView: View {
    @State private var selectedSection: DecoderLabSection
    @Environment(\.pipLabsTransport) private var labsTransport
    @StateObject private var decoderStore: PipDecoderLabStore

    public init(
        initialSection: DecoderLabSection = .pipeline,
        store: PipDecoderLabStore? = nil
    ) {
        _selectedSection = State(initialValue: initialSection)
        _decoderStore = StateObject(wrappedValue: store ?? PipDecoderLabStore())
    }

    /// Live wiring is available when the daemon transport is attached.
    private var isLive: Bool {
        labsTransport != nil || decoderStore.isConnected
    }

    private var transportIdentity: ObjectIdentifier? {
        labsTransport.map { ObjectIdentifier($0) }
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            sectionTabs
            Divider()
            PipLabExplainer(lab: "decoder", section: selectedSection.rawValue)
            sectionContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("decoder.lab.root")
        .accessibilityLabel(
            Text("Decoder and KV Lab. \(L4Isolation.badge). Isolated predict-only research.")
        )
        .accessibilityHint(
            Text("Choose ordered logit pipeline, protocol gates, speculative draft verify or KV cache lab.")
        )
        .task(id: transportIdentity) {
            if let labsTransport {
                decoderStore.attachTransport(labsTransport)
            }
        }
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Decoder & KV Lab")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(DecoderLabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M7·3"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only research: zero live desktop input. Decoder and KV operations run on cloned local backends only.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("decoder.lab.isolation.banner")
        .accessibilityLabel(
            Text("Isolated predict-only decoder research with zero live desktop input.")
        )
    }

    private var sectionTabs: some View {
        HStack(spacing: 8) {
            ForEach(Array(DecoderLabSection.allCases.enumerated()), id: \.element.id) { index, section in
                Button {
                    selectedSection = section
                } label: {
                    Label(section.title, systemImage: section.symbolName)
                        .font(.system(size: 11, weight: .medium))
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(
                            Capsule().fill(
                                selectedSection == section
                                    ? Color.accentColor.opacity(0.16)
                                    : Color.secondary.opacity(0.08)
                            )
                        )
                }
                .buttonStyle(.plain)
                .keyboardShortcut(KeyEquivalent(Character("\(index + 1)")), modifiers: [.command])
                .accessibilityIdentifier(section.accessibilityIdentifier)
                .accessibilityLabel(Text(section.title))
                .accessibilityAddTraits(selectedSection == section ? [.isSelected] : [])
            }
            Spacer(minLength: 0)
        }
    }

    @ViewBuilder
    private var sectionContent: some View {
        switch selectedSection {
        case .pipeline:
            if isLive {
                LogitPipelineTraceView(liveStore: decoderStore)
            } else {
                LogitPipelineTraceView()
            }
        case .protocols:
            if isLive, let probe = decoderStore.probe {
                ProtocolGatePanelView(
                    model: ProtocolGatePanelModel(
                        liveProbe: probe,
                        provenanceLabel: decoderStore.provenanceLabel
                    )
                )
            } else {
                ProtocolGatePanelView()
            }
        case .speculative:
            SpeculativeDraftVerifyView()
        case .kv:
            KVCacheLabView()
        }
    }
}

struct DecoderLabView_Previews: PreviewProvider {
    static var previews: some View {
        DecoderLabView()
    }
}
