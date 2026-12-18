// Pip v2 · Chat·3 unified workspace shell.
//
// Two cohesive modes inside one standard macOS window:
// * Chat mode: Sidebar (collapsible) · Transcript (primary) · Inspector (collapsible).
// * Labs mode: Inline Deep Labs Studio (primary) · Compact Chat Companion rail
//   (collapsible & resizable, default 300 pt) so chat stays available without
//   competing with the active lab.

import SwiftUI

public struct PipChatWorkspaceView: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore
    private let onRestartEngine: (() -> Void)?
    private let openWorkbench: ((L4WorkbenchTab) -> Void)?
    private let l4TabRegistry: L4WorkbenchRegistry?
    @State private var chatRailWidth: CGFloat = PipLabsLayoutMetrics.defaultChatRailWidth

    public init(
        store: PipChatStore,
        onRestartEngine: (() -> Void)? = nil,
        openWorkbench: ((L4WorkbenchTab) -> Void)? = nil,
        l4TabRegistry: L4WorkbenchRegistry? = nil
    ) {
        self.store = store
        self.onRestartEngine = onRestartEngine
        self.openWorkbench = openWorkbench
        self.l4TabRegistry = l4TabRegistry
    }

    public var body: some View {
        HStack(spacing: 0) {
            if store.activeLabsTab != nil {
                labsModeLayout
            } else {
                chatModeLayout
            }
        }
        .background(theme.palette.canvas.swiftUIColor)
        .animation(theme.animation(.standard), value: store.isSidebarVisible)
        .animation(theme.animation(.standard), value: store.isInspectorVisible)
        .animation(theme.animation(.standard), value: store.activeLabsTab != nil)
        .animation(theme.animation(.standard), value: store.isLabsChatRailVisible)
    }

    // MARK: Chat-focused workspace

    @ViewBuilder
    private var chatModeLayout: some View {
        if store.isSidebarVisible {
            ChatSidebarView(store: store, onRestartEngine: onRestartEngine)
                .frame(width: 256)
                .transition(.move(edge: .leading).combined(with: .opacity))
            PipHairline(.vertical)
        }

        ChatTranscriptView(store: store, openWorkbench: openWorkbench)
            .frame(maxWidth: .infinity, maxHeight: .infinity)

        // Details (Context first) sits right of the conversation and stays open
        // while chatting; it sizes itself (340–560 pt via its own drag handle).
        if store.isInspectorVisible {
            PipHairline(.vertical)
            ChatInspectorPaneView(store: store, openWorkbench: openWorkbench, placement: .trailing)
                .fixedSize(horizontal: true, vertical: false)
                .transition(.move(edge: .trailing).combined(with: .opacity))
        }
    }

    // MARK: Labs-focused workspace (same window, compact chat companion)

    private var labsModeLayout: some View {
        GeometryReader { proxy in
            let fittedRailWidth = PipLabsLayoutMetrics.clampedChatRailWidth(
                chatRailWidth,
                availableWidth: proxy.size.width
            )
            HStack(spacing: 0) {
                PipInlineLabsView(store: store, registry: l4TabRegistry)
                    .frame(minWidth: PipLabsLayoutMetrics.minLabsWidth, maxWidth: .infinity, maxHeight: .infinity)

                if store.isLabsChatRailVisible {
                    chatRailDivider(availableWidth: proxy.size.width)
                    ChatTranscriptView(
                        store: store,
                        openWorkbench: openWorkbench,
                        isCompactRail: true
                    )
                    .frame(width: fittedRailWidth)
                    .frame(maxHeight: .infinity)
                    .transition(.move(edge: .trailing).combined(with: .opacity))
                }
            }
        }
    }

    private func chatRailDivider(availableWidth: CGFloat) -> some View {
        ZStack {
            PipHairline(.vertical)
            Rectangle()
                .fill(Color.clear)
                .frame(width: 7)
                .contentShape(Rectangle())
        }
        .frame(width: 7)
        .gesture(
            DragGesture(minimumDistance: 1)
                .onChanged { value in
                    chatRailWidth = PipLabsLayoutMetrics.clampedChatRailWidth(
                        chatRailWidth - value.translation.width,
                        availableWidth: availableWidth
                    )
                }
        )
        .accessibilityLabel("Resize chat companion")
        .accessibilityHint("Drag to resize the compact chat panel between 260 and 420 points")
    }
}
