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
        VStack(alignment: .leading, spacing: PipSpacing.betweenControls) {
            header
            subviewTabs
            Divider()
                .overlay(theme.palette.hairline.swiftUIColor)
            content
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .accessibilityElement(children: .contain)
        .accessibilityLabel(
            Text("Agent Workbench. \(L4Isolation.badge). Isolated predict-only fork.")
        )
    }

    private var header: some View {
        HStack(alignment: .firstTextBaseline, spacing: PipSpacing.withinGroup) {
            Text("Agent Workbench")
                .font(PipTypeRole.title.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text(L4Isolation.badge)
                .font(PipTypeRole.metadata.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.accentInk.swiftUIColor)
                .padding(.horizontal, 8)
                .padding(.vertical, 2)
                .background(Capsule().fill(theme.palette.accent.swiftUIColor))
            Spacer(minLength: 0)
            Text("Fork-local · live desktop untouched")
                .font(PipTypeRole.caption.font(in: theme))
                .foregroundStyle(theme.palette.muted.swiftUIColor)
        }
    }

    private var subviewTabs: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            ForEach(L4AgentSubview.allCases) { subview in
                subviewButton(subview)
            }
            Spacer(minLength: 0)
        }
    }

    private func subviewButton(_ subview: L4AgentSubview) -> some View {
        let registered = subviews.isRegistered(subview)
        return Button {
            selectedSubview = subview
        } label: {
            HStack(spacing: 4) {
                Text(subview.title)
                if !registered {
                    Image(systemName: "lock.slash")
                        .accessibilityHidden(true)
                }
            }
            .font(PipTypeRole.metadata.font(in: theme, weight: .medium))
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(
                Capsule().fill(
                    selectedSubview == subview
                        ? theme.palette.accent.swiftUIColor.opacity(0.16)
                        : theme.palette.panel.swiftUIColor
                )
            )
            .overlay(
                Capsule().stroke(
                    selectedSubview == subview
                        ? theme.palette.accent.swiftUIColor
                        : theme.palette.hairline.swiftUIColor,
                    lineWidth: 1
                )
            )
        }
        .buttonStyle(.plain)
        .foregroundStyle(theme.palette.ink.swiftUIColor)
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
