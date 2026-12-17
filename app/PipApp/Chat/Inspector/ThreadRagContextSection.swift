// Pip v2 · P1·2 Per-thread RAG context controls inside the Chat Inspector.
//
// Lets the user attach a local RAG collection to the active thread, toggle
// injection on/off, tune Top-K, Lexical↔Semantic RRF balance (α), min score,
// and prompt token budget, and jump directly to the live Retrieval Inspector.

import SwiftUI

struct ThreadRagContextSection: View {
    @Environment(\.pipTheme) private var theme
    @ObservedObject private var store: PipChatStore

    @State private var draftAlpha: Double = 0.5
    @State private var draftMinScore: Double = 0.0
    @State private var syncedThreadId: String?

    init(store: PipChatStore) {
        self.store = store
    }

    private var currentConfig: ThreadRagConfig {
        store.selectedThread?.thread.ragConfig ?? ThreadRagConfig()
    }

    private var selectedCollectionTag: String {
        currentConfig.collectionId ?? ""
    }

    var body: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            headerRow

            if store.selectedThread == nil {
                Text("Select or create a thread to configure local RAG context.")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)
            } else {
                controlsBody
            }
        }
        .padding(PipSpacing.betweenControls)
        .background(theme.palette.canvas.swiftUIColor)
        .clipShape(RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: PipRadius.medium, style: .continuous)
                .stroke(theme.palette.hairline.swiftUIColor, lineWidth: 1)
        )
        .onAppear {
            syncDrafts()
        }
        .onChange(of: store.selectedThread?.thread.ragConfig) { _, _ in
            syncDrafts()
        }
        .onChange(of: store.selectedThreadId) { _, _ in
            syncDrafts()
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Thread RAG context settings")
    }

    private var headerRow: some View {
        HStack(spacing: 6) {
            Image(systemName: "books.vertical")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(
                    currentConfig.isActive
                        ? theme.palette.accent.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
                .accessibilityHidden(true)
            Text("RAG Context")
                .font(PipTypeRole.caption.font(in: theme, weight: .semibold))
                .foregroundStyle(theme.palette.ink.swiftUIColor)
            Text(currentConfig.isActive ? "Active" : "Off")
                .font(PipTypeRole.caption.font(in: theme, weight: .medium))
                .foregroundStyle(
                    currentConfig.isActive
                        ? theme.palette.success.swiftUIColor
                        : theme.palette.muted.swiftUIColor
                )
            Spacer(minLength: 0)
            Button {
                Task { await store.refreshRagCollections() }
            } label: {
                Image(systemName: "arrow.clockwise")
                    .font(.system(size: 11))
            }
            .buttonStyle(.borderless)
            .foregroundStyle(theme.palette.muted.swiftUIColor)
            .help("Refresh local RAG collections")
            .accessibilityLabel("Refresh RAG collections")

            Button {
                store.openLabs(.agent)
            } label: {
                Text("Inspector →")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
            }
            .buttonStyle(.borderless)
            .help("Open Live Retrieval Inspector in Deep Labs")
            .accessibilityLabel("Open Live Retrieval Inspector")
        }
    }

    private var controlsBody: some View {
        VStack(alignment: .leading, spacing: PipSpacing.withinGroup) {
            Toggle(
                isOn: Binding(
                    get: { currentConfig.enabled },
                    set: { newValue in
                        var next = currentConfig
                        next.enabled = newValue
                        if newValue, (next.collectionId ?? "").isEmpty, let first = store.ragCollections.first {
                            next.collectionId = first.id
                        }
                        commit(next)
                    }
                )
            ) {
                Text("Retrieve local context before answering")
                    .font(PipTypeRole.metadata.font(in: theme))
                    .foregroundStyle(theme.palette.ink.swiftUIColor)
            }
            .toggleStyle(.switch)
            .controlSize(.small)

            VStack(alignment: .leading, spacing: 4) {
                Text("Collection")
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.muted.swiftUIColor)

                Picker(
                    "RAG Collection",
                    selection: Binding(
                        get: { selectedCollectionTag },
                        set: { newTag in
                            var next = currentConfig
                            next.collectionId = newTag.isEmpty ? nil : newTag
                            if newTag.isEmpty {
                                next.enabled = false
                            }
                            commit(next)
                        }
                    )
                ) {
                    Text("None (disabled)").tag("")
                    if let currentId = currentConfig.collectionId,
                       !currentId.isEmpty,
                       !store.ragCollections.contains(where: { $0.id == currentId }) {
                        Text("Collection \(currentId.prefix(8))…").tag(currentId)
                    }
                    ForEach(store.ragCollections) { collection in
                        Text("\(collection.name) (\(collection.chunkCount) chunks)")
                            .tag(collection.id)
                    }
                }
                .pickerStyle(.menu)
                .labelsHidden()
                .accessibilityLabel("RAG Collection")
            }

            if store.ragCollections.isEmpty {
                HStack(spacing: 6) {
                    Text("No indexed collections yet.")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Button("Manage in Retrieval Inspector") {
                        store.openLabs(.agent)
                    }
                    .buttonStyle(.borderless)
                    .font(PipTypeRole.caption.font(in: theme))
                    .foregroundStyle(theme.palette.accent.swiftUIColor)
                }
            }

            if currentConfig.enabled || !(currentConfig.collectionId ?? "").isEmpty {
                Divider()
                    .overlay(theme.palette.hairline.swiftUIColor)

                HStack {
                    Text("Top-K chunks")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Spacer()
                    Stepper(
                        value: Binding(
                            get: { currentConfig.topK },
                            set: { newValue in
                                var next = currentConfig
                                next.topK = max(1, min(50, newValue))
                                commit(next)
                            }
                        ),
                        in: 1...25
                    ) {
                        Text("\(currentConfig.topK)")
                            .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                    }
                    .controlSize(.small)
                }

                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Lexical ↔ Semantic (α)")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        Spacer()
                        Text(alphaPreviewLabel)
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                    }
                    Slider(
                        value: $draftAlpha,
                        in: 0.0...1.0,
                        step: 0.05
                    ) { editing in
                        if !editing {
                            var next = currentConfig
                            next.rrfAlpha = (draftAlpha * 100).rounded() / 100
                            commit(next)
                        }
                    }
                    .controlSize(.small)
                }

                HStack {
                    Text("Token Budget")
                        .font(PipTypeRole.caption.font(in: theme))
                        .foregroundStyle(theme.palette.muted.swiftUIColor)
                    Spacer()
                    Stepper(
                        value: Binding(
                            get: { currentConfig.maxContextTokens },
                            set: { newValue in
                                var next = currentConfig
                                next.maxContextTokens = max(250, min(16_000, newValue))
                                commit(next)
                            }
                        ),
                        in: 250...8_000,
                        step: 250
                    ) {
                        Text("\(currentConfig.maxContextTokens) tok")
                            .font(PipTypeRole.monospaced.font(in: theme, weight: .medium))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                    }
                    .controlSize(.small)
                }

                VStack(alignment: .leading, spacing: 2) {
                    HStack {
                        Text("Min Fused Score")
                            .font(PipTypeRole.caption.font(in: theme))
                            .foregroundStyle(theme.palette.muted.swiftUIColor)
                        Spacer()
                        Text(String(format: "%.4f", draftMinScore))
                            .font(PipTypeRole.monospaced.font(in: theme))
                            .foregroundStyle(theme.palette.ink.swiftUIColor)
                    }
                    Slider(
                        value: $draftMinScore,
                        in: 0.0...0.05,
                        step: 0.002
                    ) { editing in
                        if !editing {
                            var next = currentConfig
                            next.minScore = (draftMinScore * 1_000).rounded() / 1_000
                            commit(next)
                        }
                    }
                    .controlSize(.small)
                }
            }
        }
    }

    private var alphaPreviewLabel: String {
        ThreadRagConfig(rrfAlpha: draftAlpha).alphaBalanceLabel
    }

    private func syncDrafts() {
        syncedThreadId = store.selectedThreadId
        draftAlpha = currentConfig.rrfAlpha
        draftMinScore = currentConfig.minScore
    }

    private func commit(_ config: ThreadRagConfig) {
        Task {
            await store.updateSelectedThreadRag(config)
        }
    }
}
