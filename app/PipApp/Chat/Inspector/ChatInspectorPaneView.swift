// Pip v2 · Chat·4 inspector pane container.
//
// The right-hand detail pane: resizable (340–560 pt via the leading divider),
// segmented tab bar with ⌘1–⌘4 shortcuts, Pop Out support and a Close button.
// The four tabs live in their own files and only this container (plus the
// pop-out window) composes them.

import SwiftUI

public extension ChatInspectorTab {
    /// Resolve a ⌘1–⌘4 shortcut number into a tab, or nil outside 1...4.
    static func forShortcutNumber(_ number: Int) -> ChatInspectorTab? {
        allCases.first { $0.shortcutNumber == number }
    }
}

public struct ChatInspectorPaneView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let openWorkbench: ((L4WorkbenchTab) -> Void)?
    @State private var width: CGFloat = 380

    public init(
        store: PipChatStore,
        openWorkbench: ((L4WorkbenchTab) -> Void)? = nil
    ) {
        self.store = store
        self.openWorkbench = openWorkbench
    }

    public var body: some View {
        HStack(spacing: 0) {
            divider
            content
        }
        .frame(width: width)
        .background(theme.palette.panel.swiftUIColor)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Inspector pane")
    }

    private var divider: some View {
        Rectangle()
            .fill(Color.clear)
            .frame(width: 5)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 1)
                    .onChanged { value in
                        width = min(560, max(340, width - value.translation.width))
                    }
            )
            .accessibilityLabel("Resize inspector")
            .accessibilityHint("Drag to resize the inspector between 340 and 560 points")
    }

    private var content: some View {
        VStack(spacing: 0) {
            header
            Rectangle()
                .fill(theme.palette.hairline.swiftUIColor)
                .frame(height: 1)
            paneBody
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var header: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Picker("Inspector tab", selection: $store.inspectorTab) {
                ForEach(ChatInspectorTab.allCases) { tab in
                    Text(tab.title).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Inspector pane tab")
            .accessibilityHint("⌘1–⌘4 switch tabs")

            Spacer(minLength: 0)

            Button {
                popOut()
            } label: {
                Image(systemName: "rectangle.on.rectangle")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("Open this pane in its own window")
            .accessibilityLabel("Pop Out Inspector")

            Button {
                store.closeInspector()
            } label: {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .accessibilityLabel("Close Inspector")
        }
        .padding(.horizontal, PipSpacing.drawerHorizontal)
        .padding(.vertical, PipSpacing.barVertical)
    }

    @ViewBuilder
    private var paneBody: some View {
        switch store.inspectorTab {
        case .reasoning:
            ReasoningInspectorPaneView(store: store)
        case .tools:
            ToolsInspectorPaneView(store: store)
        case .settings:
            SettingsInspectorPaneView(store: store)
        case .labs:
            WorkbenchBridgePaneView(openWorkbench: openWorkbench)
        }
    }

    private func popOut() {
        let popout = PopoutPaneWindowController(
            store: store,
            tab: store.inspectorTab,
            openWorkbench: openWorkbench
        )
        popout.present()
    }
}
