// Pip v2 · P1·2 Swift tests for per-thread RAG toggle, inline citations,
// `/v1/rag/*` client CRUD/index/query, and live `RetrievalInspectorStore`.
//
// All HTTP tests use an isolated `URLProtocol` stub on `.ephemeral` sessions
// and mock transports so everything runs offline with zero Python or GPU state.

import Foundation
import PipSchema
import PipShell
import XCTest

final class PipRAGViewTests: XCTestCase {
    // MARK: - Isolated URLProtocol stub

    private struct StubResponse {
        let statusCode: Int
        let headers: [String: String]
        let body: Data

        init(
            statusCode: Int = 200,
            headers: [String: String] = ["Content-Type": "application/json"],
            body: Data
        ) {
            self.statusCode = statusCode
            self.headers = headers
            self.body = body
        }
    }

    private final class RAGStubURLProtocol: URLProtocol {
        static let lock = NSLock()
        static var handler: ((URLRequest, Data?) throws -> StubResponse)?

        override class func canInit(with request: URLRequest) -> Bool { true }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

        override func startLoading() {
            Self.lock.lock()
            let currentHandler = Self.handler
            Self.lock.unlock()

            guard let currentHandler else {
                client?.urlProtocol(self, didFailWithError: URLError(.unknown))
                return
            }

            let body = Self.readBody(from: request)
            do {
                let stub = try currentHandler(request, body)
                let response = HTTPURLResponse(
                    url: request.url!,
                    statusCode: stub.statusCode,
                    httpVersion: "HTTP/1.1",
                    headerFields: stub.headers
                )!
                client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
                if !stub.body.isEmpty {
                    client?.urlProtocol(self, didLoad: stub.body)
                }
                client?.urlProtocolDidFinishLoading(self)
            } catch {
                client?.urlProtocol(self, didFailWithError: error)
            }
        }

        override func stopLoading() {}

        private static func readBody(from request: URLRequest) -> Data? {
            if let body = request.httpBody {
                return body
            }
            guard let stream = request.httpBodyStream else { return nil }
            stream.open()
            defer { stream.close() }
            var data = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while stream.hasBytesAvailable {
                let count = stream.read(&buffer, maxLength: buffer.count)
                if count <= 0 { break }
                data.append(buffer, count: count)
            }
            return data.isEmpty ? nil : data
        }
    }

    private func makeSession() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [RAGStubURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func setHandler(_ handler: @escaping (URLRequest, Data?) throws -> StubResponse) {
        RAGStubURLProtocol.lock.lock()
        RAGStubURLProtocol.handler = handler
        RAGStubURLProtocol.lock.unlock()
    }

    override func tearDown() {
        RAGStubURLProtocol.lock.lock()
        RAGStubURLProtocol.handler = nil
        RAGStubURLProtocol.lock.unlock()
        super.tearDown()
    }

    // MARK: - SSE & Model Decoding

    func testDecodeRagRetrievedSSEEventAndCitationHelpers() throws {
        let payload = #"""
        {
          "type": "rag_retrieved",
          "run_id": "run-42",
          "collection_id": "col-docs",
          "query": "How does RRF fusion work?",
          "citations": [
            {
              "chunk_id": "chk-1",
              "source_path": "/Users/dev/project/docs/retriever.md",
              "line_start": 10,
              "line_end": 28,
              "heading_path": "Hybrid Retrieval > Weighted RRF",
              "text": "Weighted Reciprocal Rank Fusion combines BM25 and cosine similarity.",
              "token_estimate": 24,
              "bm25_rank": 1,
              "bm25_score": 5.25,
              "vector_rank": 2,
              "vector_score": 0.884,
              "fused_score": 0.016258,
              "included_in_budget": true,
              "excluded_reason": null
            }
          ],
          "used_tokens": 24,
          "max_context_tokens": 2000,
          "timing_ms": {"total_ms": 6.4, "bm25_ms": 1.2},
          "lexical_only": false
        }
        """#

        let event = ChatStreamEvent.decode(eventName: "rag_retrieved", data: payload)
        guard case .ragRetrieved(let retrieved) = event else {
            XCTFail("Expected .ragRetrieved, got \(String(describing: event))")
            return
        }

        XCTAssertEqual(retrieved.runId, "run-42")
        XCTAssertEqual(retrieved.collectionId, "col-docs")
        XCTAssertEqual(retrieved.query, "How does RRF fusion work?")
        XCTAssertEqual(retrieved.usedTokens, 24)
        XCTAssertEqual(retrieved.maxContextTokens, 2000)
        XCTAssertFalse(retrieved.lexicalOnly)
        XCTAssertEqual(retrieved.citations.count, 1)

        let citation = retrieved.citations[0]
        XCTAssertEqual(citation.sourceBasename, "retriever.md")
        XCTAssertEqual(citation.lineRangeLabel, "L10–28")
        XCTAssertEqual(citation.fusedScoreLabel, "0.0163")
        XCTAssertEqual(citation.bm25ScoreLabel, "5.250")
        XCTAssertEqual(citation.vectorScoreLabel, "0.884")
        XCTAssertTrue(citation.includedInBudget)

        let meta = retrieved.turnMeta
        XCTAssertEqual(meta.budgetSummary, "24 / 2000 tok")
        XCTAssertEqual(meta.totalTimingMs ?? 0, 6.4, accuracy: 0.001)
    }

    func testDecodePersistedCitationsAndLegacyBackwardCompatibility() throws {
        // Legacy JSON without rag_config / rag_citations / rag_meta must still decode.
        let legacyThreadJSON = #"""
        {
          "id": "th-legacy",
          "title": "Legacy Thread",
          "workspace_path": "/tmp/ws",
          "model_id": "gemma4",
          "provider_preset": "local_ollama",
          "system_prompt": "",
          "reasoning_effort": "off",
          "created_at_ms": 1000,
          "updated_at_ms": 1000,
          "turn_count": 1,
          "tool_call_count": 0
        }
        """#
        let legacyThread = try ChatJSON.decoder().decode(ChatThread.self, from: Data(legacyThreadJSON.utf8))
        XCTAssertFalse(legacyThread.ragConfig.enabled)
        XCTAssertNil(legacyThread.ragConfig.collectionId)
        XCTAssertFalse(legacyThread.ragConfig.isActive)

        let persistedTurnJSON = #"""
        {
          "id": "turn-2",
          "thread_id": "th-1",
          "sequence": 1,
          "role": "assistant",
          "content": "Based on the notes, RRF merges ranks.",
          "reasoning_text": "",
          "reasoning_provenance": "unavailable",
          "model_id": "gemma4",
          "status": "completed",
          "config_snapshot": {},
          "created_at_ms": 2000,
          "tool_calls": [],
          "rag_citations": [
            {
              "chunk_id": "c-9",
              "source_path": "/docs/notes.md",
              "line_start": 4,
              "line_end": 4,
              "heading_path": "Overview",
              "text": "RRF merges ranks.",
              "token_estimate": 6,
              "fused_score": 0.0155,
              "included_in_budget": true
            }
          ],
          "rag_meta": {
            "collection_id": "col-1",
            "query": "What is RRF?",
            "used_tokens": 6,
            "max_context_tokens": 1000,
            "timing_ms": {"total_ms": 3.1},
            "lexical_only": true
          }
        }
        """#
        let turn = try ChatJSON.decoder().decode(ChatTurn.self, from: Data(persistedTurnJSON.utf8))
        XCTAssertEqual(turn.ragCitations.count, 1)
        XCTAssertEqual(turn.ragCitations[0].lineRangeLabel, "L4")
        XCTAssertEqual(turn.ragMeta?.collectionId, "col-1")
        XCTAssertEqual(turn.ragMeta?.lexicalOnly, true)
    }

    // MARK: - PipLabsAPIClient RAG CRUD / Index / Query

    func testLabsAPIClientRagCRUDIndexAndQueryEndpoints() async throws {
        var requests: [(method: String, path: String, auth: String?, body: [String: Any]?)] = []

        setHandler { req, body in
            let parsedBody = body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            requests.append((
                method: req.httpMethod ?? "",
                path: req.url?.path ?? "",
                auth: req.value(forHTTPHeaderField: "Authorization"),
                body: parsedBody
            ))

            switch (req.httpMethod ?? "", req.url?.path ?? "") {
            case ("GET", "/v1/rag/collections"):
                let json = #"""
                {
                  "collections": [
                    {
                      "id": "col-1",
                      "name": "Engineering Docs",
                      "root_paths": ["/Users/dev/docs"],
                      "chunk_strategy": "markdown_heading",
                      "chunk_size": 512,
                      "chunk_overlap": 64,
                      "embed_model": "nomic-embed-text",
                      "created_at": 1735000000,
                      "document_count": 3,
                      "chunk_count": 14,
                      "last_indexed_at": 1735000100
                    }
                  ]
                }
                """#
                return StubResponse(body: Data(json.utf8))

            case ("POST", "/v1/rag/collections"):
                let json = #"""
                {
                  "id": "col-2",
                  "name": "API Specs",
                  "root_paths": ["/Users/dev/specs"],
                  "chunk_strategy": "code_ast",
                  "chunk_size": 512,
                  "chunk_overlap": 64,
                  "embed_model": "nomic-embed-text",
                  "created_at": 1735000200,
                  "document_count": 0,
                  "chunk_count": 0,
                  "last_indexed_at": null
                }
                """#
                return StubResponse(statusCode: 201, body: Data(json.utf8))

            case ("POST", "/v1/rag/collections/col-2/index"):
                let json = #"""
                {
                  "collection_id": "col-2",
                  "files_scanned": 5,
                  "files_indexed": 4,
                  "files_skipped": 1,
                  "files_removed": 0,
                  "chunks_created": 18,
                  "chunks_removed": 0,
                  "redactions_applied": 2,
                  "redactions_by_kind": {"api_key": 2},
                  "embed_model": "nomic-embed-text",
                  "embedding_dim": 768,
                  "lexical_only": false,
                  "duration_ms": 42.5,
                  "skipped_reasons": {"binary": 1},
                  "collection": {
                    "id": "col-2",
                    "name": "API Specs",
                    "root_paths": ["/Users/dev/specs"],
                    "chunk_strategy": "code_ast",
                    "chunk_size": 512,
                    "chunk_overlap": 64,
                    "embed_model": "nomic-embed-text",
                    "created_at": 1735000200,
                    "document_count": 4,
                    "chunk_count": 18,
                    "last_indexed_at": 1735000300
                  }
                }
                """#
                return StubResponse(body: Data(json.utf8))

            case ("POST", "/v1/rag/query"):
                let json = #"""
                {
                  "query": "bearer authentication",
                  "collection_ids": ["col-2"],
                  "top_k": 4,
                  "rrf_alpha": 0.7,
                  "rrf_k": 60,
                  "min_score": 0.005,
                  "max_context_tokens": 1500,
                  "hits": [
                    {
                      "chunk_id": "chk-auth-1",
                      "doc_id": "doc-1",
                      "collection_id": "col-2",
                      "source_path": "/Users/dev/specs/auth.md",
                      "line_start": 1,
                      "line_end": 12,
                      "heading_path": "Auth > Bearer",
                      "text": "Every loopback request carries Authorization: Bearer <token>.",
                      "token_estimate": 15,
                      "bm25_rank": 1,
                      "bm25_score": 4.9,
                      "vector_rank": 1,
                      "vector_score": 0.93,
                      "fused_score": 0.016393,
                      "included_in_budget": true,
                      "excluded_reason": null
                    }
                  ],
                  "used_tokens": 15,
                  "included_count": 1,
                  "excluded_count": 0,
                  "lexical_candidates": 3,
                  "vector_candidates": 4,
                  "timing_ms": {"total_ms": 5.4},
                  "lexical_only": false
                }
                """#
                return StubResponse(body: Data(json.utf8))

            case ("DELETE", "/v1/rag/collections/col-2"):
                return StubResponse(body: Data(#"{"deleted":"col-2"}"#.utf8))

            default:
                XCTFail("Unexpected request: \(req.httpMethod ?? "") \(req.url?.path ?? "")")
                return StubResponse(statusCode: 404, body: Data())
            }
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49210")!,
            token: "rag-secret-token",
            session: makeSession()
        )

        let listed = try await client.listRagCollections()
        XCTAssertEqual(listed.count, 1)
        XCTAssertEqual(listed[0].summaryBadge, "3 docs · 14 chunks")

        let created = try await client.createRagCollection(
            RagCreateCollectionRequest(
                name: "API Specs",
                rootPaths: ["/Users/dev/specs"],
                chunkStrategy: "code_ast"
            )
        )
        XCTAssertEqual(created.id, "col-2")
        XCTAssertEqual(created.chunkStrategy, "code_ast")

        let indexSummary = try await client.indexRagCollection(
            id: "col-2",
            request: RagIndexRequest(allowLexicalOnly: true, background: false)
        )
        XCTAssertEqual(indexSummary.filesIndexed, 4)
        XCTAssertEqual(indexSummary.chunksCreated, 18)
        XCTAssertEqual(indexSummary.redactionsApplied, 2)
        XCTAssertEqual(indexSummary.collection?.chunkCount, 18)

        let queryResp = try await client.queryRag(
            RagQueryRequest(
                collectionId: "col-2",
                query: "bearer authentication",
                topK: 4,
                rrfAlpha: 0.7,
                minScore: 0.005,
                maxContextTokens: 1500
            )
        )
        XCTAssertEqual(queryResp.hits.count, 1)
        XCTAssertEqual(queryResp.hits[0].bm25RankLabel, "#1")
        XCTAssertEqual(queryResp.hits[0].vectorRankLabel, "#1")
        XCTAssertEqual(queryResp.hits[0].budgetBadgeLabel, "In Budget")
        XCTAssertEqual(queryResp.totalLatencyLabel, "5.4 ms")

        try await client.deleteRagCollection(id: "col-2")

        XCTAssertEqual(requests.count, 5)
        XCTAssertTrue(requests.allSatisfy { $0.auth == "Bearer rag-secret-token" })
        XCTAssertEqual(requests[3].body?["top_k"] as? Int, 4)
        XCTAssertEqual(requests[3].body?["rrf_alpha"] as? Double, 0.7)
    }

    func testChatHTTPClientUpdateThreadRagCallsPatchEndpoint() async throws {
        var capturedMethod: String?
        var capturedPath: String?
        var capturedBody: [String: Any]?

        setHandler { req, body in
            capturedMethod = req.httpMethod
            capturedPath = req.url?.path
            capturedBody = body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            let json = #"""
            {
              "id": "th-9",
              "title": "RAG Thread",
              "workspace_path": "/tmp/ws",
              "model_id": "gemma4",
              "provider_preset": "local_ollama",
              "system_prompt": "",
              "reasoning_effort": "off",
              "created_at_ms": 1000,
              "updated_at_ms": 2000,
              "turn_count": 0,
              "tool_call_count": 0,
              "rag_collection_id": "col-abc",
              "rag_config": {
                "enabled": true,
                "collection_id": "col-abc",
                "top_k": 7,
                "rrf_alpha": 0.65,
                "min_score": 0.01,
                "max_context_tokens": 2500
              }
            }
            """#
            return StubResponse(body: Data(json.utf8))
        }

        let client = PipChatHTTPClient(
            baseURL: URL(string: "http://127.0.0.1:49210")!,
            token: "chat-tok",
            session: makeSession()
        )
        let updated = try await client.updateThreadRag(
            id: "th-9",
            config: ThreadRagConfig(
                enabled: true,
                collectionId: "col-abc",
                topK: 7,
                rrfAlpha: 0.65,
                minScore: 0.01,
                maxContextTokens: 2500
            )
        )

        XCTAssertEqual(capturedMethod, "PATCH")
        XCTAssertEqual(capturedPath, "/threads/th-9/rag")
        XCTAssertEqual(capturedBody?["enabled"] as? Bool, true)
        XCTAssertEqual(capturedBody?["collection_id"] as? String, "col-abc")
        XCTAssertEqual(capturedBody?["top_k"] as? Int, 7)
        XCTAssertTrue(updated.ragConfig.isActive)
        XCTAssertEqual(updated.ragCollectionId, "col-abc")
        XCTAssertEqual(updated.ragConfig.maxContextTokens, 2500)
    }

    // MARK: - PipChatStore per-thread RAG & live citation streaming

    @MainActor
    func testPipChatStoreUpdatesThreadRagAndStreamsCitationsBeforeTokens() async {
        let chatTransport = MockRagChatTransport()
        let labsTransport = MockRagLabsTransport()
        let store = PipChatStore(transport: chatTransport, labsTransport: labsTransport)

        await store.bootstrap()
        XCTAssertEqual(store.ragCollections.count, 1)
        XCTAssertEqual(store.selectedThread?.thread.ragConfig.isActive, false)

        let newConfig = ThreadRagConfig(
            enabled: true,
            collectionId: "col-mock-1",
            topK: 6,
            rrfAlpha: 0.75,
            minScore: 0.005,
            maxContextTokens: 1800
        )
        await store.updateSelectedThreadRag(newConfig)
        XCTAssertEqual(store.selectedThread?.thread.ragConfig, newConfig)
        XCTAssertEqual(chatTransport.lastUpdatedRagConfig, newConfig)

        await store.sendMessage("Explain the zero-authority fence")
        let assistantTurn = store.selectedThread?.turns.last
        XCTAssertEqual(assistantTurn?.role, "assistant")
        XCTAssertEqual(assistantTurn?.content, "Zero-authority fencing prevents prompt injection.")
        XCTAssertEqual(assistantTurn?.ragCitations.count, 1)
        XCTAssertEqual(assistantTurn?.ragCitations.first?.sourceBasename, "security.md")
        XCTAssertEqual(assistantTurn?.ragMeta?.usedTokens, 32)
        XCTAssertTrue(store.streamingRagCitations.isEmpty)
    }

    // MARK: - RetrievalInspectorStore live & sample modes

    @MainActor
    func testRetrievalInspectorStoreOfflineSampleAndLiveTransitions() async {
        // Offline sample mode
        let offlineStore = RetrievalInspectorStore(transport: nil)
        XCTAssertFalse(offlineStore.isLiveConnected)
        XCTAssertEqual(offlineStore.modeBadgeLabel, "Sample Mode (Offline)")
        XCTAssertFalse(offlineStore.collections.isEmpty)
        XCTAssertNotNil(offlineStore.lastQueryResponse)

        // Bind live mock transport
        let mockLabs = MockRagLabsTransport()
        await offlineStore.bind(transport: mockLabs)
        XCTAssertTrue(offlineStore.isLiveConnected)
        XCTAssertEqual(offlineStore.modeBadgeLabel, "Live Loopback (/v1/rag)")
        XCTAssertEqual(offlineStore.collections.map(\.id), ["col-mock-1"])

        // Create collection
        offlineStore.newCollectionName = "Local Notes"
        offlineStore.addManualPath("/Users/dev/notes")
        let created = await offlineStore.createCollection()
        XCTAssertNotNil(created)
        XCTAssertEqual(offlineStore.collections.count, 2)
        XCTAssertEqual(offlineStore.selectedCollectionId, created?.id)

        // Index collection
        let summary = await offlineStore.indexCollection()
        XCTAssertEqual(summary?.filesIndexed, 2)
        XCTAssertEqual(summary?.redactionsApplied, 1)
        XCTAssertEqual(offlineStore.lastIndexSummary, summary)

        // Tune query knobs and run sandbox query
        offlineStore.queryText = "security fence"
        offlineStore.topK = 3
        offlineStore.rrfAlpha = 0.85
        offlineStore.minScore = 0.004
        offlineStore.maxContextTokens = 1200
        let response = await offlineStore.runQuery()
        XCTAssertEqual(mockLabs.lastQueryRequest?.topK, 3)
        XCTAssertEqual(mockLabs.lastQueryRequest?.rrfAlpha, 0.85)
        XCTAssertEqual(mockLabs.lastQueryRequest?.minScore, 0.004)
        XCTAssertEqual(mockLabs.lastQueryRequest?.maxContextTokens, 1200)
        XCTAssertEqual(response?.hits.count, 1)
        XCTAssertEqual(offlineStore.alphaBalanceLabel, "Semantic (0.85)")

        // Delete collection
        if let createdId = created?.id {
            await offlineStore.deleteCollection(id: createdId)
            XCTAssertFalse(offlineStore.collections.contains { $0.id == createdId })
        }

        // Verify MemoryLayerSection includes .retrieval and MemoryView accepts custom store
        XCTAssertTrue(MemoryLayerSection.allCases.contains(.retrieval))
        _ = MemoryView(model: .sample(), retrievalStore: offlineStore)
    }
}

// MARK: - Deterministic mock transports

private final class MockRagLabsTransport: PipLabsTransport {
    var collections: [RagCollection] = [
        RagCollection(
            id: "col-mock-1",
            name: "Security Docs",
            rootPaths: ["/tmp/security"],
            chunkStrategy: "markdown_heading",
            documentCount: 2,
            chunkCount: 8
        ),
    ]
    var lastQueryRequest: RagQueryRequest?

    func fetchCapabilities() async throws -> LabCapabilities {
        LabCapabilities(
            activeProvider: "local_ollama",
            providerKind: "ollama",
            mlxInstalled: false,
            whiteboxSupported: false,
            loraSupported: false,
            provenance: .liveOllama
        )
    }

    func fetchMemory() async throws -> LabMemoryStatus {
        LabMemoryStatus()
    }

    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] {
        []
    }

    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        throw PipChatAPIError.notConnected
    }

    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }

    func listRagCollections() async throws -> [RagCollection] {
        collections
    }

    func createRagCollection(_ request: RagCreateCollectionRequest) async throws -> RagCollection {
        let col = RagCollection(
            id: "col-created-\(collections.count + 1)",
            name: request.name,
            rootPaths: request.rootPaths,
            chunkStrategy: request.chunkStrategy,
            chunkSize: request.chunkSize,
            chunkOverlap: request.chunkOverlap,
            embedModel: request.embedModel
        )
        collections.insert(col, at: 0)
        return col
    }

    func deleteRagCollection(id: String) async throws {
        collections.removeAll { $0.id == id }
    }

    func indexRagCollection(id: String, request: RagIndexRequest) async throws -> RagIndexSummary {
        var updated: RagCollection?
        if let idx = collections.firstIndex(where: { $0.id == id }) {
            let old = collections[idx]
            let next = RagCollection(
                id: old.id,
                name: old.name,
                rootPaths: old.rootPaths,
                chunkStrategy: old.chunkStrategy,
                chunkSize: old.chunkSize,
                chunkOverlap: old.chunkOverlap,
                embedModel: old.embedModel,
                createdAt: old.createdAt,
                documentCount: 2,
                chunkCount: 6,
                lastIndexedAt: 1_735_001_000
            )
            collections[idx] = next
            updated = next
        }
        return RagIndexSummary(
            collectionId: id,
            filesScanned: 2,
            filesIndexed: 2,
            chunksCreated: 6,
            redactionsApplied: 1,
            embedModel: "nomic-embed-text",
            lexicalOnly: request.allowLexicalOnly,
            durationMs: 12.0,
            collection: updated
        )
    }

    func queryRag(_ request: RagQueryRequest) async throws -> RagQueryResponse {
        lastQueryRequest = request
        return RagQueryResponse(
            query: request.query,
            collectionIds: [request.collectionId],
            topK: request.topK,
            rrfAlpha: request.rrfAlpha,
            minScore: request.minScore,
            maxContextTokens: request.maxContextTokens,
            hits: [
                RagRetrievalHit(
                    chunkId: "hit-1",
                    docId: "doc-1",
                    collectionId: request.collectionId,
                    sourcePath: "/tmp/security/fence.md",
                    lineStart: 5,
                    lineEnd: 14,
                    headingPath: "Security > Fence",
                    text: "Retrieved context is fenced with authority=\"none\".",
                    tokenEstimate: 14,
                    bm25Rank: 1,
                    bm25Score: 4.2,
                    vectorRank: 1,
                    vectorScore: 0.91,
                    fusedScore: 0.0163,
                    includedInBudget: true
                ),
            ],
            usedTokens: 14,
            includedCount: 1,
            excludedCount: 0,
            lexicalCandidates: 1,
            vectorCandidates: 1,
            timingMs: ["total_ms": 2.3],
            lexicalOnly: false
        )
    }
}

private final class MockRagChatTransport: PipChatTransport {
    var thread = ChatThread(
        id: "th-mock-1",
        title: "Test Chat",
        workspacePath: "/tmp/ws",
        modelId: "gemma4"
    )
    var lastUpdatedRagConfig: ThreadRagConfig?

    func health() async throws -> ChatHealth { ChatHealth(model: "gemma4") }
    func listModels() async throws -> ChatModelsResponse {
        ChatModelsResponse(models: ["gemma4"], preset: "local_ollama", baseUrl: "http://127.0.0.1:11434/v1", model: "gemma4")
    }
    func fetchConfig() async throws -> ChatRuntimeConfig {
        ChatRuntimeConfig(defaultModel: "gemma4")
    }
    func saveConfig(_ config: ChatRuntimeConfig) async throws -> ChatRuntimeConfig { config }
    func listTools() async throws -> [ChatToolDefinition] { [] }
    func updateToolPolicy(toolName: String, policy: ChatToolPolicy) async throws -> [ChatToolDefinition] { [] }
    func listThreads(search: String?) async throws -> [ChatThread] { [thread] }
    func loadThread(id: String) async throws -> ChatThreadDetail {
        ChatThreadDetail(thread: thread, turns: [])
    }
    func exportThread(id: String, format: String) async throws -> Data { Data() }
    func createThread(_ request: ChatThreadCreateRequest) async throws -> ChatThread { thread }
    func patchThread(id: String, request: ChatThreadPatchRequest) async throws -> ChatThread { thread }

    func updateThreadRag(id: String, config: ThreadRagConfig) async throws -> ChatThread {
        lastUpdatedRagConfig = config
        thread = ChatThread(
            id: thread.id,
            title: thread.title,
            workspacePath: thread.workspacePath,
            modelId: thread.modelId,
            providerPreset: thread.providerPreset,
            systemPrompt: thread.systemPrompt,
            reasoningEffort: thread.reasoningEffort,
            createdAtMs: thread.createdAtMs,
            updatedAtMs: thread.updatedAtMs,
            turnCount: thread.turnCount,
            toolCallCount: thread.toolCallCount,
            ragCollectionId: config.collectionId,
            ragConfig: config
        )
        return thread
    }

    func deleteThread(id: String) async throws {}
    func forkThread(id: String, fromTurnId: String) async throws -> ChatThread { thread }

    func streamMessage(
        threadId: String,
        request: ChatSendMessageRequest
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        let citation = RagCitation(
            chunkId: "chk-sec-1",
            sourcePath: "/tmp/docs/security.md",
            lineStart: 8,
            lineEnd: 20,
            headingPath: "Fencing",
            text: "Zero-authority fence blocks prompt overrides.",
            tokenEstimate: 32,
            bm25Rank: 1,
            bm25Score: 5.5,
            vectorRank: 1,
            vectorScore: 0.94,
            fusedScore: 0.0164,
            includedInBudget: true
        )
        let meta = RagTurnMeta(
            collectionId: "col-mock-1",
            query: request.content,
            usedTokens: 32,
            maxContextTokens: 1800,
            timingMs: ["total_ms": 4.5],
            lexicalOnly: false
        )
        return AsyncThrowingStream { continuation in
            if let started = ChatStreamEvent.decode(
                eventName: "run_started",
                data: #"{"run_id":"run-1","thread_id":"\#(threadId)","turn_id":"turn-a1","model_id":"gemma4"}"#
            ) {
                continuation.yield(started)
            }
            if let turnStarted = ChatStreamEvent.decode(
                eventName: "turn_started",
                data: #"{"run_id":"run-1","turn_id":"turn-a1","model_id":"gemma4","step":1}"#
            ) {
                continuation.yield(turnStarted)
            }
            continuation.yield(.ragRetrieved(ChatRagRetrievedEvent(
                runId: "run-1",
                collectionId: "col-mock-1",
                query: request.content,
                citations: [citation],
                usedTokens: 32,
                maxContextTokens: 1800,
                timingMs: ["total_ms": 4.5],
                lexicalOnly: false
            )))
            if let delta = ChatStreamEvent.decode(
                eventName: "content_delta",
                data: #"{"run_id":"run-1","text":"Zero-authority fencing prevents prompt injection.","step":1}"#
            ) {
                continuation.yield(delta)
            }
            continuation.yield(.turnCompleted(ChatTurnCompleted(
                runId: "run-1",
                turnId: "turn-a1",
                content: "Zero-authority fencing prevents prompt injection.",
                reasoning: ChatReasoningBlock(),
                status: .completed,
                stopReason: "completed",
                steps: 1,
                toolCalls: [],
                metrics: ChatRunMetrics(),
                ragCitations: [citation],
                ragMeta: meta
            )))
            continuation.finish()
        }
    }

    func approve(runId: String, toolCallId: String, decision: ChatApprovalDecision) async throws {}
    func cancel(runId: String) async throws {}
}
