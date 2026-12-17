// Pip v2 · Chat·4 Deep Labs bridge pane.
//
// Cards that open the existing isolated M5–M9 research workbenches inline
// inside the main Pip window (with chat tucked into a compact companion rail).
// The catalog is a pure model so the mapping and the non-mutating bridge seam
// stay unit-tested.

import SwiftUI

// MARK: - Catalog (unit-tested)

public struct ChatWorkbenchCard: Equatable, Identifiable {
    public let tab: L4WorkbenchTab
    public let title: String
    public let summary: String

    public init(tab: L4WorkbenchTab, title: String, summary: String) {
        self.tab = tab
        self.title = title
        self.summary = summary
    }

    public var id: String { tab.rawValue }
}

public enum ChatWorkbenchCatalog {
    public static let cards: [ChatWorkbenchCard] = [
        ChatWorkbenchCard(
            tab: .llm,
            title: "LLM Internals & Weights / Decoder / Training",
            summary: "Model internals, weight surgery, decoder & KV labs, network extensions and training (SFT / DPO / GRPO)."
        ),
        ChatWorkbenchCard(
            tab: .reasoning,
            title: "Reasoning Workbench",
            summary: "Chain-of-thought search, scratchpads, tree budgets and cost-matched comparison."
        ),
        ChatWorkbenchCard(
            tab: .agent,
            title: "Agent Workbench & Hooks",
            summary: "Step graphs, perception/grounding lab, action schemas, context patching and memory."
        ),
        ChatWorkbenchCard(
            tab: .compare,
            title: "Compare & Lessons",
            summary: "Paired runs, sweeps, trajectory diffs and lesson conclusions."
        ),
        ChatWorkbenchCard(
            tab: .rsi,
            title: "RSI Studio",
            summary: "Gated self-improvement cycles, policy & firewall, promotion and watchdog monitors."
        ),
    ]
}

/// The single non-mutating open seam: delegates straight to the composition
/// root closure and never reads or writes `PipChatStore`.
public enum ChatWorkbenchBridge {
    public static func open(_ card: ChatWorkbenchCard, using opener: (L4WorkbenchTab) -> Void) {
        opener(card.tab)
    }
}

// MARK: - View

struct WorkbenchBridgePaneView: View {
    @Environment(\.pipTheme) private var theme
    private let openWorkbench: ((L4WorkbenchTab) -> Void)?

    init(openWorkbench: ((L4WorkbenchTab) -> Void)?) {
        self.openWorkbench = openWorkbench
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
                Text("Deep Research Workbenches")
                    .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                Text("Each workbench opens inline in this window with chat tucked to the side; nothing here changes the conversation.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
                VStack(spacing: 0) {
                    ForEach(Array(ChatWorkbenchCatalog.cards.enumerated()), id: \.element.id) { index, card in
                        if index > 0 {
                            PipHairline(.horizontal)
                        }
                        cardRow(card)
                    }
                }
                if openWorkbench == nil {
                    Text("Workbench launching is not wired yet (arrives with the Chat·5 app cutover).")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.warning.swiftUIColor)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .padding(PipSpacing.betweenControls)
        }
        .background(theme.palette.panel.swiftUIColor)
    }

    private func cardRow(_ card: ChatWorkbenchCard) -> some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Image(systemName: icon(card.tab))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
                .frame(width: 18)
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(card.title)
                    .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Text(card.summary)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
                    .fixedSize(horizontal: false, vertical: true)
            }
            Spacer(minLength: 0)
            if openWorkbench != nil {
                Button("Open →") {
                    ChatWorkbenchBridge.open(card) { tab in
                        openWorkbench?(tab)
                    }
                }
                .buttonStyle(.borderless)
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(theme.palette.accent.swiftUIColor)
                .accessibilityLabel("Open \(card.title)")
            }
        }
        .padding(.vertical, 10)
        .padding(.horizontal, 2)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("\(card.title): \(card.summary)")
    }

    private func icon(_ tab: L4WorkbenchTab) -> String {
        switch tab {
        case .llm: return "cpu"
        case .agent: return "point.3.connected.trianglepath.dotted"
        case .reasoning: return "brain.head.profile"
        case .rsi: return "arrow.trianglehead.2.clockwise.rotate.90"
        case .compare: return "arrow.left.arrow.right"
        }
    }
}
