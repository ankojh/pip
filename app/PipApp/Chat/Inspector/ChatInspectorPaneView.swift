// Pip · the Details panel (inspector container).
//
// The right-hand panel about the selected chat: resizable (340–560 pt via the
// leading divider), four plain tabs — Context, Thinking, Actions, Settings —
// with ⌘1–⌘4 shortcuts, Pop Out and Close, and a footer that opens Labs on
// this chat. The tabs live in their own files and only this container (plus
// the pop-out window) composes them.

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
    /// Which side of the transcript the panel sits on (right while chatting).
    private let placement: HorizontalEdge
    @State private var width: CGFloat = 420
    @State private var dragStartWidth: CGFloat?

    public init(
        store: PipChatStore,
        openWorkbench: ((L4WorkbenchTab) -> Void)? = nil,
        placement: HorizontalEdge = .trailing
    ) {
        self.store = store
        self.openWorkbench = openWorkbench
        self.placement = placement
    }

    public var body: some View {
        HStack(spacing: 0) {
            if placement == .trailing { divider }
            content
            if placement == .leading { divider }
        }
        .frame(width: width)
        .background(theme.palette.panel.swiftUIColor)
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Details")
    }

    private var divider: some View {
        Rectangle()
            .fill(Color.clear)
            .frame(width: 5)
            .contentShape(Rectangle())
            .gesture(
                DragGesture(minimumDistance: 1)
                    .onChanged { value in
                        let start = dragStartWidth ?? width
                        dragStartWidth = start
                        let delta = placement == .leading ? value.translation.width : -value.translation.width
                        width = min(560, max(340, start + delta))
                    }
                    .onEnded { _ in dragStartWidth = nil }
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
            // Context window and cache stay visible on every tab.
            ChatContextStatusStrip(store: store)
                .background(theme.palette.canvas.swiftUIColor.opacity(0.6))
            PipHairline(.horizontal)
            paneBody
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            PipHairline(.horizontal)
            labsFooter
        }
    }

    private var labsFooter: some View {
        Button {
            if let openWorkbench {
                openWorkbench(.llm)
            } else {
                store.openLabs(.llm)
            }
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "flask")
                    .font(.system(size: 11))
                    .accessibilityHidden(true)
                Text("Explore this chat in Labs")
                    .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                Spacer(minLength: 0)
                Image(systemName: "chevron.right")
                    .font(.system(size: 9, weight: .semibold))
                    .accessibilityHidden(true)
            }
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .padding(.horizontal, PipSpacing.drawerHorizontal)
            .padding(.vertical, 10)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .help("Look inside the model, compare answers and train — all tied to this chat (⌘⇧L)")
        .accessibilityLabel("Explore this chat in Labs")
    }

    private var header: some View {
        HStack(spacing: PipSpacing.withinGroup) {
            Picker("Details tab", selection: $store.inspectorTab) {
                ForEach(ChatInspectorTab.allCases) { tab in
                    Text(tab.title).tag(tab)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .accessibilityLabel("Details tab")
            .accessibilityHint("⌘1–⌘5 switch tabs")

            Spacer(minLength: 0)

            Button {
                popOut()
            } label: {
                Image(systemName: "rectangle.on.rectangle")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("Open in its own window")
            .accessibilityLabel("Pop Out Details")

            Button {
                store.closeInspector()
            } label: {
                Image(systemName: "xmark")
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("Hide details")
            .accessibilityLabel("Close Details")
        }
        .padding(.horizontal, PipSpacing.drawerHorizontal)
        .padding(.vertical, PipSpacing.barVertical)
    }

    @ViewBuilder
    private var paneBody: some View {
        switch store.inspectorTab {
        case .context:
            ContextInspectorPaneView(store: store)
        case .reasoning:
            ReasoningInspectorPaneView(store: store)
        case .tools:
            ToolsInspectorPaneView(store: store)
        case .settings:
            SettingsInspectorPaneView(store: store)
        case .learn:
            LearnInspectorPaneView(store: store, openWorkbench: openWorkbench)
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
