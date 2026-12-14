// L4 Reasoning Workbench surface container (M6·1).
//
// Self-contained SwiftUI with no native capture, actuation or permission module.
// Registers the `.reasoning` tab through the frozen M5·1 `L4WorkbenchRegistry`
// seam, labels exposed-text provenance strictly, shows the causal-claim
// disclaimer and disables unsupported operations with a concrete reason.

import SwiftUI

public enum ReasoningProvenance: String, CaseIterable, Identifiable, Sendable {
    case modelNativeThinking = "model_native_thinking"
    case promptedRationale = "prompted_rationale"
    case humanEdit = "human_edit"
    case summary = "summary"
    case providerSummarized = "provider_summarized"

    public var id: String { rawValue }

    public var label: String {
        switch self {
        case .modelNativeThinking: return "Model-native thinking (exposed)"
        case .promptedRationale: return "Prompted rationale"
        case .humanEdit: return "Human edit"
        case .summary: return "Summary"
        case .providerSummarized: return "Provider summarized (raw tokens unavailable)"
        }
    }

    public var rawTokensAvailable: Bool {
        self != .providerSummarized
    }

    public var accessibilityIdentifier: String {
        "reasoning.provenance.\(rawValue)"
    }
}

public enum ReasoningSection: String, CaseIterable, Identifiable, Sendable {
    case inspector
    case scratchpad
    case searchTree
    case costCompare

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .inspector: return "Exposed CoT inspector"
        case .scratchpad: return "Scratchpad editor & replay"
        case .searchTree: return "Best-of-N, critic & Tier 3 tree"
        case .costCompare: return "Cost-matched compare"
        }
    }

    public var symbolName: String {
        switch self {
        case .inspector: return "text.magnifyingglass"
        case .scratchpad: return "square.and.pencil"
        case .searchTree: return "tree"
        case .costCompare: return "scale.3d"
        }
    }

    public var accessibilityIdentifier: String {
        "reasoning.tab.\(rawValue)"
    }
}

public enum ReasoningClaim {
    public static let causalScope = "measured_intervention_on_this_model_input_run_only"
    public static let disclaimer = "Causal claims are limited to the measured intervention on this model, input, and run; editing exposed text neither reveals nor proves hidden model reasoning."
    public static let rawTokensUnavailable = "Underlying raw tokens are unavailable for provider-summarized traces and are never fabricated."
    public static let criticIsolation = "The editable critic sees only the visible goal, candidate text and visible observation; evaluator ground truth is never accessible."
    public static let tier3Isolation = "Tier 3 executes strictly inside resettable M0.2 synthetic world snapshots with zero live desktop input."
}

/// Registers the M6·1 Reasoning tab through the frozen M5·1 registry seam.
public enum ReasoningTabRegistration {
    public static let tab: L4WorkbenchTab = .reasoning
    public static let owningTicket = "M6·1"
    public static let registrationID = "reasoning"
    public static let disclosureLevel = "L4"
    public static let apiVersion = "m6.1.reasoning-workbench.v1"

    @discardableResult
    public static func register(in registry: L4WorkbenchRegistry = .shared) throws -> Bool {
        try registry.register(.reasoning) { AnyView(ReasoningWorkbenchView()) }
        return true
    }
}

public struct ReasoningWorkbenchView: View {
    public static let registrationID = "reasoning"
    public static let displayName = "Reasoning Workbench"
    public static let disclosureLevel = "L4"

    @State private var selectedSection: ReasoningSection

    public init(initialSection: ReasoningSection = .inspector) {
        _selectedSection = State(initialValue: initialSection)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            header
            isolationBanner
            provenanceLegend
            sectionTabs
            Divider()
            sectionContent
        }
        .padding(16)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .focusable(true)
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("reasoning.tab.root")
        .accessibilityLabel(Text("Reasoning Workbench. \(L4Isolation.badge). Predict only, zero desktop input."))
        .accessibilityHint(Text("Choose trace inspector, scratchpad editor, search tree or cost-matched compare."))
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            Text("Reasoning Workbench")
                .font(.system(size: 17, weight: .semibold))
            Text(L4Isolation.badge)
                .font(.system(size: 10, weight: .semibold))
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(Color.accentColor.opacity(0.16)))
                .accessibilityLabel(Text(L4Isolation.badge))
            Spacer()
            Text("L4 · \(ReasoningTabRegistration.owningTicket)")
                .font(.system(size: 10))
                .foregroundStyle(.secondary)
                .accessibilityLabel(Text("Disclosure level L4, owned by M6·1"))
        }
    }

    private var isolationBanner: some View {
        Label(
            "Isolated predict-only research: zero live desktop input. Provider-summarized raw tokens are unavailable and never fabricated.",
            systemImage: "lock.shield"
        )
        .font(.system(size: 11))
        .foregroundStyle(.secondary)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityIdentifier("reasoning.isolation.banner")
        .accessibilityLabel(Text("Isolated predict-only research with zero live desktop input."))
    }

    private var provenanceLegend: some View {
        HStack(spacing: 6) {
            ForEach(ReasoningProvenance.allCases) { item in
                Text(item.rawValue)
                    .font(.system(size: 9, weight: .medium))
                    .padding(.horizontal, 6)
                    .padding(.vertical, 2)
                    .background(Capsule().fill(Color.secondary.opacity(0.12)))
                    .accessibilityIdentifier(item.accessibilityIdentifier)
                    .accessibilityLabel(Text(item.label))
            }
            Spacer(minLength: 0)
        }
    }

    private var sectionTabs: some View {
        HStack(spacing: 8) {
            ForEach(ReasoningSection.allCases) { section in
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
        case .inspector:
            TraceInspectorView()
        case .scratchpad:
            ScratchpadEditorView()
        case .searchTree:
            SearchTreeBudgetView()
        case .costCompare:
            CostMatchedCompareView()
        }
    }
}

struct ReasoningWorkbenchView_Previews: PreviewProvider {
    static var previews: some View {
        ReasoningWorkbenchView()
    }
}
