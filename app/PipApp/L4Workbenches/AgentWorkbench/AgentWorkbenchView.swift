// Agent Workbench container (M5·1).
//
// The Agent tab hosts the M5·1 subviews (step graph and hook lab, grounding lab,
// action schema editor, context and step patching) plus the memory editor seat
// owned by M5·2. An unregistered seat renders its honest unavailable notice from
// `L4AgentSubviewRegistry`; M5·1 never fakes memory content.

import SwiftUI

public struct AgentWorkbenchView: View {
    @Environment(\.pipTheme) private var theme
    @State private var selectedSubview: L4AgentSubview

    public let subviews: L4AgentSubviewRegistry

    public init(
        subviews: L4AgentSubviewRegistry = .shared,
        initialSubview: L4AgentSubview = .stepGraph
    ) {
        self.subviews = subviews
        _selectedSubview = State(initialValue: initialSubview)
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            header
                .padding(.horizontal, PipSpacing.betweenControls)
                .padding(.top, 14)
                .padding(.bottom, 6)
            subviewTabs
                .padding(.horizontal, PipSpacing.betweenControls)
            PipHairline(.horizontal)
            PipLabExplainer(lab: "agent", section: selectedSubview.rawValue, insetsItself: true)
            content
                .padding(PipSpacing.betweenControls)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .background(theme.palette.canvas.swiftUIColor)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(
            Text("Agent Workbench. \(L4Isolation.badge). Isolated predict-only fork.")
        )
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
                Text("Agent Workbench")
                    .font(PipTypeRole.body.font(in: theme, weight: .semibold))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
                Spacer(minLength: 0)
                Text("Fork-local · live desktop untouched")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            }
            HStack(spacing: 4) {
                Image(systemName: "lock.shield")
                    .font(.system(size: 11))
                    .accessibilityHidden(true)
                Text(L4Isolation.badge)
            }
            .font(PipTypeRole.caption.font(in: theme))
            .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private var subviewTabs: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 16) {
                ForEach(L4AgentSubview.allCases) { subview in
                    subviewButton(subview)
                }
            }
        }
    }

    private func subviewButton(_ subview: L4AgentSubview) -> some View {
        let registered = subviews.isRegistered(subview)
        return PipUnderlineTab(
            subview.title,
            isSelected: selectedSubview == subview,
            role: .metadata,
            trailingSymbol: registered ? nil : "lock.slash"
        ) {
            selectedSubview = subview
        }
        .accessibilityLabel(
            Text(registered ? subview.title : "\(subview.title), unavailable")
        )
        .accessibilityHint(Text(registered ? "" : subview.unavailableNotice))
    }

    @ViewBuilder
    private var content: some View {
        switch subviews.resolve(selectedSubview) {
        case .registered(let view):
            view
        case .unavailable(let notice):
            L4UnavailableWorkbenchView(subviewNotice: notice)
        }
    }
}
