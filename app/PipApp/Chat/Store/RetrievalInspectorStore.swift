// Pip v2 · P1·2 Live Retrieval Inspector Store & SwiftUI environment seam.
//
// Keeps all Foundation / Combine / AppKit (`NSOpenPanel`) plumbing out of
// `L4Workbenches/AgentWorkbench/MemoryView.swift` so that M5·2 parity checks
// remain strictly satisfied while `MemoryView` drives real `/v1/rag/*` CRUD,
// incremental indexing, and live hybrid BM25 + vector RRF queries.

#if canImport(AppKit)
import AppKit
#endif
import Combine
import Foundation
import SwiftUI

// MARK: - SwiftUI Environment key for `PipLabsTransport`

private struct PipLabsTransportKey: EnvironmentKey {
    static let defaultValue: PipLabsTransport? = nil
}

public extension EnvironmentValues {
    var pipLabsTransport: PipLabsTransport? {
        get { self[PipLabsTransportKey.self] }
        set { self[PipLabsTransportKey.self] = newValue }
    }
}

// MARK: - Retrieval Inspector Store

@MainActor
public final class RetrievalInspectorStore: ObservableObject {
    public struct ChunkStrategyOption: Identifiable, Equatable {
        public let id: String
        public let label: String
    }

    public static let chunkStrategyOptions: [ChunkStrategyOption] = [
        ChunkStrategyOption(id: "recursive_text", label: "Recursive Text"),
        ChunkStrategyOption(id: "markdown_heading", label: "Markdown Headings"),
        ChunkStrategyOption(id: "code_ast", label: "Code AST / Functions"),
        ChunkStrategyOption(id: "fixed_token", label: "Fixed Token Window"),
    ]

    // Collections & mode
    @Published public private(set) var collections: [RagCollection] = []
    @Published public var selectedCollectionId: String?
    @Published public private(set) var isLiveConnected = false
    @Published public private(set) var isLoadingCollections = false
    @Published public private(set) var isIndexing = false
    @Published public private(set) var isQuerying = false

    // Create collection form
    @Published public var newCollectionName = ""
    @Published public var newCollectionRootPaths: [String] = []
    @Published public var newCollectionChunkStrategy = "recursive_text"
    @Published public var newCollectionEmbedModel = "nomic-embed-text"

    // Interactive Retrieval Sandbox knobs
    @Published public var queryText = ""
    @Published public var topK = 5
    @Published public var rrfAlpha = 0.5
    @Published public var minScore = 0.0
    @Published public var maxContextTokens = 2_000
    @Published public var allowLexicalOnly = true

    // Live results & diagnostics
    @Published public private(set) var lastIndexSummary: RagIndexSummary?
    @Published public private(set) var lastQueryResponse: RagQueryResponse?
    @Published public private(set) var lastError: String?

    private var transport: PipLabsTransport?

    public init(transport: PipLabsTransport? = nil) {
        self.transport = transport
        if transport != nil {
            self.isLiveConnected = true
        } else {
            loadSampleState()
        }
    }

    // MARK: - Derived labels (Foundation-free consumption in MemoryView)

    public var selectedCollection: RagCollection? {
        guard let id = selectedCollectionId else { return collections.first }
        return collections.first { $0.id == id } ?? collections.first
    }

    public var modeBadgeLabel: String {
        isLiveConnected ? "Live Loopback (/v1/rag)" : "Sample Mode (Offline)"
    }

    public var alphaBalanceLabel: String {
        if rrfAlpha <= 0.15 {
            return "Lexical (\(String(format: "%.2f", rrfAlpha)))"
        }
        if rrfAlpha >= 0.85 {
            return "Semantic (\(String(format: "%.2f", rrfAlpha)))"
        }
        return "Hybrid (\(String(format: "%.2f", rrfAlpha)))"
    }

    public var minScoreLabel: String {
        String(format: "%.4f", minScore)
    }

    public var tokenBudgetLabel: String {
        "\(maxContextTokens) tok"
    }

    // MARK: - Transport binding

    public func bind(transport: PipLabsTransport?) async {
        let sameReference = (self.transport === transport)
        self.transport = transport
        if transport != nil {
            isLiveConnected = true
            if !sameReference || collections.isEmpty {
                await loadCollections()
            }
        } else {
            isLiveConnected = false
            if !sameReference || collections.isEmpty {
                loadSampleState()
            }
        }
    }

    // MARK: - Collection CRUD & indexing

    public func loadCollections() async {
        guard let transport else {
            loadSampleState()
            return
        }
        isLoadingCollections = true
        defer { isLoadingCollections = false }
        do {
            let loaded = try await transport.listRagCollections()
            collections = loaded
            if let current = selectedCollectionId, loaded.contains(where: { $0.id == current }) {
                selectedCollectionId = current
            } else {
                selectedCollectionId = loaded.first?.id
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    @discardableResult
    public func createCollection(
        name: String? = nil,
        rootPaths: [String]? = nil,
        chunkStrategy: String? = nil,
        embedModel: String? = nil
    ) async -> RagCollection? {
        let resolvedName = (name ?? newCollectionName).trimmingCharacters(in: .whitespacesAndNewlines)
        guard !resolvedName.isEmpty else {
            lastError = "Collection name cannot be empty."
            return nil
        }
        let resolvedPaths = rootPaths ?? newCollectionRootPaths
        let resolvedStrategy = chunkStrategy ?? newCollectionChunkStrategy
        let resolvedEmbedModel = (embedModel ?? newCollectionEmbedModel)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let embedValue = resolvedEmbedModel.isEmpty ? "nomic-embed-text" : resolvedEmbedModel

        guard let transport else {
            let synthetic = RagCollection(
                id: "sample-\(UUID().uuidString.prefix(8))",
                name: resolvedName,
                rootPaths: resolvedPaths,
                chunkStrategy: resolvedStrategy,
                embedModel: embedValue,
                documentCount: resolvedPaths.count,
                chunkCount: resolvedPaths.count * 4
            )
            collections.insert(synthetic, at: 0)
            selectedCollectionId = synthetic.id
            newCollectionName = ""
            newCollectionRootPaths = []
            lastError = nil
            return synthetic
        }

        do {
            let created = try await transport.createRagCollection(
                RagCreateCollectionRequest(
                    name: resolvedName,
                    rootPaths: resolvedPaths,
                    chunkStrategy: resolvedStrategy,
                    embedModel: embedValue
                )
            )
            collections.insert(created, at: 0)
            selectedCollectionId = created.id
            newCollectionName = ""
            newCollectionRootPaths = []
            lastError = nil
            return created
        } catch {
            lastError = Self.describe(error)
            return nil
        }
    }

    public func deleteCollection(id: String) async {
        guard let transport else {
            collections.removeAll { $0.id == id }
            if selectedCollectionId == id {
                selectedCollectionId = collections.first?.id
            }
            lastError = nil
            return
        }
        do {
            try await transport.deleteRagCollection(id: id)
            collections.removeAll { $0.id == id }
            if selectedCollectionId == id {
                selectedCollectionId = collections.first?.id
            }
            lastError = nil
        } catch {
            lastError = Self.describe(error)
        }
    }

    @discardableResult
    public func indexCollection(
        id: String? = nil,
        allowLexicalOnly: Bool? = nil
    ) async -> RagIndexSummary? {
        guard let targetId = id ?? selectedCollection?.id else {
            lastError = "Select a collection to index."
            return nil
        }
        let lexicalFallback = allowLexicalOnly ?? self.allowLexicalOnly

        guard let transport else {
            let summary = RagIndexSummary(
                collectionId: targetId,
                filesScanned: 4,
                filesIndexed: 4,
                filesSkipped: 0,
                filesRemoved: 0,
                chunksCreated: 12,
                chunksRemoved: 0,
                redactionsApplied: 1,
                embedModel: "nomic-embed-text",
                lexicalOnly: lexicalFallback,
                durationMs: 18.4
            )
            lastIndexSummary = summary
            lastError = nil
            return summary
        }

        isIndexing = true
        defer { isIndexing = false }
        do {
            let summary = try await transport.indexRagCollection(
                id: targetId,
                request: RagIndexRequest(
                    paths: nil,
                    allowLexicalOnly: lexicalFallback,
                    background: false
                )
            )
            lastIndexSummary = summary
            if let updated = summary.collection,
               let idx = collections.firstIndex(where: { $0.id == updated.id }) {
                collections[idx] = updated
            } else {
                await loadCollections()
            }
            lastError = nil
            return summary
        } catch {
            lastError = Self.describe(error)
            return nil
        }
    }

    // MARK: - Interactive Retrieval Sandbox

    @discardableResult
    public func runQuery() async -> RagQueryResponse? {
        let trimmed = queryText.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            lastError = "Enter a query to inspect retrieval ranking."
            return nil
        }
        guard let targetId = selectedCollection?.id else {
            lastError = "Select or create a collection first."
            return nil
        }

        guard let transport else {
            let response = Self.sampleQueryResponse(
                collectionId: targetId,
                query: trimmed,
                topK: topK,
                rrfAlpha: rrfAlpha,
                minScore: minScore,
                maxContextTokens: maxContextTokens
            )
            lastQueryResponse = response
            lastError = nil
            return response
        }

        isQuerying = true
        defer { isQuerying = false }
        do {
            let response = try await transport.queryRag(
                RagQueryRequest(
                    collectionId: targetId,
                    query: trimmed,
                    topK: topK,
                    rrfAlpha: rrfAlpha,
                    minScore: minScore,
                    maxContextTokens: maxContextTokens,
                    allowLexicalOnly: allowLexicalOnly
                )
            )
            lastQueryResponse = response
            lastError = nil
            return response
        } catch {
            lastError = Self.describe(error)
            return nil
        }
    }

    // MARK: - Folder / file picker

    public func addManualPath(_ rawPath: String) {
        let trimmed = rawPath.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !newCollectionRootPaths.contains(trimmed) else { return }
        newCollectionRootPaths.append(trimmed)
    }

    public func removeNewPath(_ path: String) {
        newCollectionRootPaths.removeAll { $0 == path }
    }

    public func pickFolders() {
        #if canImport(AppKit)
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = true
        panel.prompt = "Add to Collection"
        panel.message = "Choose local folders or text files to index in Pip's local RAG store."
        if panel.runModal() == .OK {
            for url in panel.urls {
                addManualPath(url.path)
            }
        }
        #endif
    }

    public func dismissError() {
        lastError = nil
    }

    // MARK: - Offline sample fixtures

    private func loadSampleState() {
        collections = Self.sampleCollections()
        selectedCollectionId = collections.first?.id
        if queryText.isEmpty {
            queryText = "hybrid RRF retrieval security fence"
        }
        lastQueryResponse = Self.sampleQueryResponse(
            collectionId: selectedCollectionId ?? "sample-pip-docs",
            query: queryText,
            topK: topK,
            rrfAlpha: rrfAlpha,
            minScore: minScore,
            maxContextTokens: maxContextTokens
        )
    }

    public static func sampleCollections() -> [RagCollection] {
        [
            RagCollection(
                id: "sample-pip-docs",
                name: "Pip Architecture Notes (Sample)",
                rootPaths: ["/workspace/docs/architecture"],
                chunkStrategy: "markdown_heading",
                chunkSize: 512,
                chunkOverlap: 64,
                embedModel: "nomic-embed-text",
                createdAt: 1_735_000_000,
                documentCount: 6,
                chunkCount: 28,
                lastIndexedAt: 1_735_000_120
            ),
        ]
    }

    public static func sampleQueryResponse(
        collectionId: String = "sample-pip-docs",
        query: String = "hybrid RRF retrieval security fence",
        topK: Int = 5,
        rrfAlpha: Double = 0.5,
        minScore: Double = 0.0,
        maxContextTokens: Int = 2_000
    ) -> RagQueryResponse {
        let hits: [RagRetrievalHit] = [
            RagRetrievalHit(
                chunkId: "sample-chunk-1",
                docId: "sample-doc-1",
                collectionId: collectionId,
                sourcePath: "/workspace/docs/architecture/rag_security.md",
                lineStart: 12,
                lineEnd: 29,
                headingPath: "RAG Architecture > Zero-Authority Fencing",
                text: "Retrieved chunks are injected inside <retrieved_context authority=\"none\"> and can never override system policy or authorize tool execution.",
                tokenEstimate: 34,
                bm25Rank: 1,
                bm25Score: 6.42,
                vectorRank: 1,
                vectorScore: 0.912,
                fusedScore: 0.016393,
                includedInBudget: true
            ),
            RagRetrievalHit(
                chunkId: "sample-chunk-2",
                docId: "sample-doc-2",
                collectionId: collectionId,
                sourcePath: "/workspace/docs/architecture/hybrid_rrf.md",
                lineStart: 40,
                lineEnd: 63,
                headingPath: "Hybrid Retrieval > Reciprocal Rank Fusion",
                text: "Weighted RRF combines SQLite FTS5 BM25 ranks with cosine similarity over float32 embeddings controlled by rrf_alpha in [0.0, 1.0].",
                tokenEstimate: 31,
                bm25Rank: 2,
                bm25Score: 4.85,
                vectorRank: 2,
                vectorScore: 0.847,
                fusedScore: 0.016129,
                includedInBudget: true
            ),
        ].filter { $0.fusedScore >= minScore }.prefix(max(1, topK)).map { $0 }

        let used = hits.reduce(0) { $0 + $1.tokenEstimate }
        return RagQueryResponse(
            query: query,
            collectionIds: [collectionId],
            topK: topK,
            rrfAlpha: rrfAlpha,
            rrfK: 60,
            minScore: minScore,
            maxContextTokens: maxContextTokens,
            hits: hits,
            usedTokens: used,
            includedCount: hits.count,
            excludedCount: 0,
            lexicalCandidates: hits.count,
            vectorCandidates: hits.count,
            timingMs: ["total_ms": 4.2, "bm25_ms": 1.1, "vector_ms": 2.8],
            lexicalOnly: false
        )
    }

    private static func describe(_ error: Error) -> String {
        if let api = error as? PipChatAPIError {
            return api.description
        }
        return String(describing: error)
    }
}
