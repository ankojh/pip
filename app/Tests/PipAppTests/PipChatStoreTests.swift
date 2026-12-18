// Pip v2 · Chat·3 store tests.
//
// Every acceptance behaviour of `PipChatStore` runs against `FakeChatTransport`,
// a deterministic in-memory transport: thread CRUD, fork/delete, live streaming
// buffers, the verbatim approval gate, cancel/error finalization, pane
// visibility transitions and Keychain-only API key handling. No Python process,
// socket or Keychain entry is ever touched; all fixtures are invented.

import Foundation
import PipSchema
import PipShell
import XCTest

// MARK: - Fakes

@MainActor
final class FakeChatTransport: PipChatTransport {
    var health = ChatHealth(status: "ok", model: "gemma:12b", modelCount: 1)
    var config = ChatRuntimeConfig(defaultModel: "gemma:12b", reasoningEffort: .off)
    var models: [String] = ["gemma:12b", "llama3:8b"]
    var tools: [ChatToolDefinition] = []
    var threads: [ChatThread] = []
    var details: [String: ChatThreadDetail] = [:]
    var approvals: [(runId: String, toolCallId: String, decision: ChatApprovalDecision)] = []
    var cancels: [String] = []
    var failHealth = false
    var failStreamWith: Error?
    var streamHandler: ((ChatSendMessageRequest) -> AsyncThrowingStream<ChatStreamEvent, Error>)?
    var createdRequests: [ChatThreadCreateRequest] = []
    var patches: [(id: String, request: ChatThreadPatchRequest)] = []
    var policyUpdates: [(name: String, policy: ChatToolPolicy)] = []
    var savedConfigs: [ChatRuntimeConfig] = []
    var contextPreviews: [String: ChatContextPreview] = [:]
    var contextRequests: [String] = []
    private var threadCounter = 0

    var forkRequests: [(id: String, request: ChatForkRequest)] = []
    var contextPatches: [(threadId: String, turnId: String, request: ChatTurnContextPatchRequest)] = []

    func patchTurnContext(threadId: String, turnId: String, request: ChatTurnContextPatchRequest) async throws -> ChatTurn {
        contextPatches.append((threadId: threadId, turnId: turnId, request: request))
        guard let detail = details[threadId], let index = detail.turns.firstIndex(where: { $0.id == turnId }) else {
            throw PipChatAPIError.http(status: 404, code: "store_error", message: "missing")
        }
        let turn = detail.turns[index]
        var excluded = turn.contextExcluded
        var override = turn.contextOverride
        if request.reset { excluded = false; override = nil }
        if let value = request.excluded, !request.reset { excluded = value }
        if request.clearOverride { override = nil }
        if let text = request.overrideText { override = text == turn.content ? nil : text }
        let updated = ChatTurn(
            id: turn.id, threadId: turn.threadId, sequence: turn.sequence, role: turn.role,
            content: turn.content, contextExcluded: excluded, contextOverride: override
        )
        var turns = detail.turns
        turns[index] = updated
        details[threadId] = ChatThreadDetail(thread: detail.thread, turns: turns)
        return updated
    }

    func forkThread(id: String, request: ChatForkRequest) async throws -> ChatThread {
        forkRequests.append((id: id, request: request))
        guard let source = threads.first(where: { $0.id == id }),
              let sourceTurns = details[id]?.turns,
              let target = sourceTurns.first(where: { $0.id == request.fromTurnId }) else {
            throw PipChatAPIError.http(status: 404, code: "store_error", message: "missing")
        }
        threadCounter += 1
        let kept = sourceTurns.filter {
            request.includeTarget ? $0.sequence <= target.sequence : $0.sequence < target.sequence
        }
        let fork = ChatThread(
            id: "fork-\(threadCounter)",
            title: request.title ?? "\(source.title) (fork)",
            workspacePath: source.workspacePath,
            modelId: source.modelId,
            providerPreset: source.providerPreset,
            systemPrompt: source.systemPrompt,
            reasoningEffort: source.reasoningEffort,
            createdAtMs: 3,
            updatedAtMs: 3,
            turnCount: kept.count,
            toolCallCount: 0
        )
        threads.insert(fork, at: 0)
        details[fork.id] = ChatThreadDetail(thread: fork, turns: kept)
        return fork
    }

    func threadContext(id: String) async throws -> ChatContextPreview {
        contextRequests.append(id)
        if let preview = contextPreviews[id] { return preview }
        throw PipChatAPIError.http(status: 404, code: "store_error", message: "missing")
    }

    func health() async throws -> ChatHealth {
        if failHealth { throw PipChatAPIError.http(status: 502, code: "down", message: "down") }
        return health
    }

    func listModels() async throws -> ChatModelsResponse {
        ChatModelsResponse(models: models, preset: "local_ollama", baseUrl: "", model: models.first ?? "")
    }

    func fetchConfig() async throws -> ChatRuntimeConfig { config }

    func saveConfig(_ config: ChatRuntimeConfig) async throws -> ChatRuntimeConfig {
        savedConfigs.append(config)
        self.config = config
        return config
    }

    func listTools() async throws -> [ChatToolDefinition] { tools }

    func updateToolPolicy(toolName: String, policy: ChatToolPolicy) async throws -> [ChatToolDefinition] {
        policyUpdates.append((name: toolName, policy: policy))
        return tools
    }

    func listThreads(search: String?) async throws -> [ChatThread] {
        if let search, !search.isEmpty {
            return threads.filter { $0.title.localizedCaseInsensitiveContains(search) }
        }
        return threads
    }

    func loadThread(id: String) async throws -> ChatThreadDetail {
        details[id] ?? ChatThreadDetail(thread: ChatThread(id: id, title: "Untitled", workspacePath: "/tmp"))
    }

    func exportThread(id: String, format: String) async throws -> Data {
        Data("# \(format) export of \(id)\n".utf8)
    }

    func createThread(_ request: ChatThreadCreateRequest) async throws -> ChatThread {
        createdRequests.append(request)
        threadCounter += 1
        let thread = ChatThread(
            id: "new-\(threadCounter)",
            title: request.title,
            workspacePath: request.workspacePath ?? "/tmp",
            modelId: request.modelId ?? "",
            reasoningEffort: (request.reasoningEffort ?? .off).rawValue,
            createdAtMs: 1,
            updatedAtMs: 1,
            turnCount: 0,
            toolCallCount: 0
        )
        threads.insert(thread, at: 0)
        details[thread.id] = ChatThreadDetail(thread: thread, turns: [])
        return thread
    }

    func patchThread(id: String, request: ChatThreadPatchRequest) async throws -> ChatThread {
        patches.append((id: id, request: request))
        guard let index = threads.firstIndex(where: { $0.id == id }) else {
            throw PipChatAPIError.http(status: 404, code: "not_found", message: "missing")
        }
        let current = threads[index]
        let updated = ChatThread(
            id: current.id,
            title: request.title ?? current.title,
            workspacePath: request.workspacePath ?? current.workspacePath,
            modelId: request.modelId ?? current.modelId,
            providerPreset: current.providerPreset,
            systemPrompt: request.systemPrompt ?? current.systemPrompt,
            reasoningEffort: (request.reasoningEffort ?? current.reasoningEffortValue).rawValue,
            createdAtMs: current.createdAtMs,
            updatedAtMs: 2,
            turnCount: current.turnCount,
            toolCallCount: current.toolCallCount
        )
        threads[index] = updated
        details[id]?.thread = updated
        return updated
    }

    func deleteThread(id: String) async throws {
        threads.removeAll { $0.id == id }
        details[id] = nil
    }

    func forkThread(id: String, fromTurnId: String) async throws -> ChatThread {
        guard let source = threads.first(where: { $0.id == id }) else {
            throw PipChatAPIError.http(status: 404, code: "not_found", message: "missing")
        }
        threadCounter += 1
        let fork = ChatThread(
            id: "fork-\(threadCounter)",
            title: "\(source.title) (fork)",
            workspacePath: source.workspacePath,
            modelId: source.modelId,
            providerPreset: source.providerPreset,
            systemPrompt: source.systemPrompt,
            reasoningEffort: source.reasoningEffort,
            createdAtMs: 3,
            updatedAtMs: 3,
            turnCount: 0,
            toolCallCount: 0
        )
        threads.insert(fork, at: 0)
        details[fork.id] = ChatThreadDetail(thread: fork, turns: [])
        return fork
    }

    func streamMessage(
        threadId: String,
        request: ChatSendMessageRequest
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        if let failStreamWith {
            return AsyncThrowingStream { continuation in
                continuation.finish(throwing: failStreamWith)
            }
        }
        if let streamHandler {
            return streamHandler(request)
        }
        return AsyncThrowingStream { continuation in
            continuation.finish()
        }
    }

    func approve(runId: String, toolCallId: String, decision: ChatApprovalDecision) async throws {
        approvals.append((runId: runId, toolCallId: toolCallId, decision: decision))
    }

    func cancel(runId: String) async throws {
        cancels.append(runId)
    }
}

final class FakeChatSecrets: ChatSecretStoring {
    var secret: String?

    func load() throws -> String? { secret }
    func store(_ secret: String) throws { self.secret = secret }
    func delete() throws { secret = nil }
}

/// Drives one SSE stream by hand so tests can observe live mid-stream state.
final class ChatStreamDriver {
    let stream: AsyncThrowingStream<ChatStreamEvent, Error>
    private let continuation: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation

    init() {
        var captured: AsyncThrowingStream<ChatStreamEvent, Error>.Continuation?
        stream = AsyncThrowingStream { continuation in
            captured = continuation
        }
        guard let captured else {
            fatalError("continuation was not captured")
        }
        continuation = captured
    }

    func yield(_ event: ChatStreamEvent) { continuation.yield(event) }
    func finish() { continuation.finish() }
    func fail(_ error: Error) { continuation.finish(throwing: error) }
}

// MARK: - Fixtures

@MainActor
private func makeThread(
    id: String = "t1",
    title: String = "First chat",
    workspace: String = "/Users/dev/project",
    model: String = "gemma:12b"
) -> ChatThread {
    ChatThread(
        id: id,
        title: title,
        workspacePath: workspace,
        modelId: model,
        providerPreset: ChatProviderPreset.localOllama.rawValue,
        systemPrompt: "",
        reasoningEffort: ChatReasoningEffort.off.rawValue,
        createdAtMs: 1_000,
        updatedAtMs: 2_000,
        turnCount: 0,
        toolCallCount: 0
    )
}

@MainActor
private func makeDetail(_ thread: ChatThread, turns: [ChatTurn] = []) -> ChatThreadDetail {
    ChatThreadDetail(thread: thread, turns: turns)
}

// MARK: - Tests

@MainActor
final class PipChatStoreTests: XCTestCase {
    private func makeStore(transport: FakeChatTransport, secrets: FakeChatSecrets = FakeChatSecrets()) -> PipChatStore {
        PipChatStore(transport: transport, secrets: secrets)
    }

    private func seededFake(threads: [ChatThread]) -> FakeChatTransport {
        let fake = FakeChatTransport()
        fake.threads = threads
        for thread in threads {
            fake.details[thread.id] = makeDetail(thread)
        }
        return fake
    }

    private func waitUntil(
        iterations: Int = 3_000,
        _ condition: @escaping () -> Bool
    ) async -> Bool {
        for _ in 0..<iterations {
            if condition() { return true }
            await Task.yield()
        }
        return condition()
    }

    private func event(_ type: String, _ body: String) -> ChatStreamEvent {
        ChatStreamEvent.decode(eventName: type, data: body)!
    }

    // MARK: - Bootstrap

    func testBootstrapLoadsConfigToolsModelsAndFirstThread() async {
        let fake = seededFake(threads: [makeThread(id: "t1"), makeThread(id: "t2", title: "Second")])
        fake.tools = [
            ChatToolDefinition(
                name: "read_file",
                description: "read",
                riskLevel: .read,
                policy: .auto,
                parameters: [:]
            )
        ]
        let store = makeStore(transport: fake)

        await store.bootstrap()

        XCTAssertTrue(store.isBootstrapped)
        XCTAssertEqual(store.connectionState, .connected)
        XCTAssertEqual(store.selectedThreadId, "t1")
        XCTAssertEqual(store.selectedThread?.thread.title, "First chat")
        XCTAssertEqual(store.runtimeConfig?.defaultModel, "gemma:12b")
        XCTAssertEqual(store.selectedModel, "gemma:12b")
        XCTAssertEqual(store.availableModels, ["gemma:12b", "llama3:8b"])
        XCTAssertEqual(store.tools.map(\.name), ["read_file"])
        XCTAssertEqual(store.workspacePath, "/Users/dev/project")
        XCTAssertNil(store.lastError)
    }

    func testBootstrapWithoutThreadsLeavesSelectionEmpty() async {
        let fake = seededFake(threads: [])
        let store = makeStore(transport: fake)

        await store.bootstrap()

        XCTAssertTrue(store.isBootstrapped)
        XCTAssertNil(store.selectedThreadId)
        XCTAssertNil(store.selectedThread)
        XCTAssertEqual(store.connectionState, .connected)
    }

    func testBootstrapFailureMarksConnectionFailed() async {
        let fake = seededFake(threads: [makeThread()])
        fake.failHealth = true
        let store = makeStore(transport: fake)

        await store.bootstrap()

        XCTAssertFalse(store.isBootstrapped)
        if case .failed = store.connectionState {
            // expected
        } else {
            XCTFail("expected failed connection state, got \(store.connectionState)")
        }
        XCTAssertNotNil(store.lastError)
    }

    func testBootstrapWithoutTransportFailsHonestly() async {
        let store = PipChatStore(transport: nil)
        await store.bootstrap()
        if case .failed(let detail) = store.connectionState {
            XCTAssertTrue(detail.contains("not connected"))
        } else {
            XCTFail("expected failed state")
        }
    }

    // MARK: - Thread CRUD

    func testCreateThreadInsertsAndSelectsIt() async {
        let fake = seededFake(threads: [makeThread(id: "t1")])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.createThread()

        XCTAssertEqual(store.threads.count, 2)
        XCTAssertEqual(store.threads.first?.title, "New chat")
        XCTAssertEqual(store.selectedThreadId, store.threads.first?.id)
        XCTAssertEqual(store.selectedThread?.thread.id, store.threads.first?.id)
        XCTAssertEqual(fake.createdRequests.count, 1)
        XCTAssertEqual(fake.createdRequests[0].workspacePath, "/Users/dev/project")
        XCTAssertEqual(fake.createdRequests[0].reasoningEffort, .off)
    }

    func testSelectThreadLoadsItsDetail() async {
        let fake = seededFake(threads: [makeThread(id: "t1"), makeThread(id: "t2", title: "Second", workspace: "/other")])
        let store = makeStore(transport: fake)
        await store.bootstrap()
        XCTAssertEqual(store.selectedThreadId, "t1")

        await store.selectThread("t2")

        XCTAssertEqual(store.selectedThreadId, "t2")
        XCTAssertEqual(store.selectedThread?.thread.title, "Second")
        XCTAssertEqual(store.workspacePath, "/other")
    }

    func testDeleteThreadRemovesAndSelectsNextSurvivor() async {
        let fake = seededFake(threads: [makeThread(id: "t1"), makeThread(id: "t2", title: "Second")])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.deleteThread("t1")

        XCTAssertEqual(store.threads.map(\.id), ["t2"])
        XCTAssertEqual(store.selectedThreadId, "t2")

        await store.deleteThread("t2")

        XCTAssertTrue(store.threads.isEmpty)
        XCTAssertNil(store.selectedThreadId)
        XCTAssertNil(store.selectedThread)
    }

    func testRenameThreadUpdatesListAndSelection() async {
        let fake = seededFake(threads: [makeThread(id: "t1")])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.renameThread("t1", title: "Renamed")

        XCTAssertEqual(store.threads.first?.title, "Renamed")
        XCTAssertEqual(store.selectedThread?.thread.title, "Renamed")
        XCTAssertEqual(fake.patches.first?.request.title, "Renamed")
    }

    func testForkThreadAppendsForkAndSelectsIt() async {
        let fake = seededFake(threads: [makeThread(id: "t1")])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.forkThread(fromTurnId: "turn-0")

        XCTAssertEqual(store.threads.count, 2)
        XCTAssertEqual(store.threads.first?.title, "First chat (fork)")
        XCTAssertEqual(store.selectedThreadId, store.threads.first?.id)
    }

    func testSearchFiltersVisibleThreadsCaseInsensitively() async {
        let fake = seededFake(
            threads: [
                makeThread(id: "t1", title: "Parser fix"),
                makeThread(id: "t2", title: "Compare temps"),
            ]
        )
        let store = makeStore(transport: fake)
        await store.bootstrap()

        store.searchQuery = "parser"
        XCTAssertEqual(store.visibleThreads.map(\.id), ["t1"])

        store.searchQuery = "TEMP"
        XCTAssertEqual(store.visibleThreads.map(\.id), ["t2"])

        store.searchQuery = "   "
        XCTAssertEqual(store.visibleThreads.count, 2)
    }

    // MARK: - Streaming

    func testSendMessageStreamsAndFinalizesIntoPersistedTurns() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("hi") }
        _ = await waitUntil { store.isStreaming }

        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":"gemma:12b"}"#))
        driver.yield(event("turn_started", #"{"run_id":"run-1","turn_id":"turn-1","model_id":"gemma:12b","step":1}"#))
        driver.yield(event("reasoning_delta", #"{"run_id":"run-1","text":"need to","provenance":"native","step":1}"#))
        driver.yield(event("reasoning_delta", #"{"run_id":"run-1","text":" check","provenance":"native","step":1}"#))
        driver.yield(event("content_delta", #"{"run_id":"run-1","text":"Hel","step":1}"#))
        driver.yield(event("content_delta", #"{"run_id":"run-1","text":"lo","step":1}"#))
        driver.yield(event("metrics", #"{"run_id":"run-1","metrics":{"ttft_ms":210.5,"total_ms":1420.0,"prompt_tokens":3,"completion_tokens":2,"thinking_tokens":2},"step":1}"#))
        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-1","turn_id":"turn-1","content":"Hello","reasoning":{"text":"need to check","provenance":"native","thinking_tokens":2},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[],"metrics":{"ttft_ms":210.5,"total_ms":1420.0,"prompt_tokens":3,"completion_tokens":2,"thinking_tokens":2}}"#
            )
        )
        driver.finish()

        _ = await waitUntil { !store.isStreaming }
        await task.value

        XCTAssertFalse(store.isStreaming)
        XCTAssertNil(store.activeRunId)
        XCTAssertEqual(store.composerDraft, "")
        let turns = store.selectedThread?.turns ?? []
        XCTAssertEqual(turns.count, 2)
        XCTAssertEqual(turns[0].role, "user")
        XCTAssertEqual(turns[0].content, "hi")
        XCTAssertEqual(turns[1].role, "assistant")
        XCTAssertEqual(turns[1].content, "Hello")
        XCTAssertEqual(turns[1].reasoningText, "need to check")
        XCTAssertEqual(turns[1].reasoningProvenance, "native")
        XCTAssertEqual(turns[1].thinkingTokens, 2)
        XCTAssertEqual(turns[1].ttftMs, 210.5)
        XCTAssertEqual(turns[1].status, "completed")
    }

    func testLiveStreamingBuffersUpdateMidStream() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("hi") }
        _ = await waitUntil { store.isStreaming }

        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        driver.yield(event("content_delta", #"{"run_id":"run-1","text":"Hel","step":1}"#))
        _ = await waitUntil { store.streamingContent == "Hel" }

        XCTAssertTrue(store.isStreaming)
        XCTAssertEqual(store.activeRunId, "run-1")
        XCTAssertEqual(store.activeThreadId, "t1")
        XCTAssertEqual(store.liveTurn?.content, "Hel")
        XCTAssertEqual(store.liveTurn?.status, "streaming")

        driver.yield(event("content_delta", #"{"run_id":"run-1","text":"lo","step":1}"#))
        _ = await waitUntil { store.streamingContent == "Hello" }
        XCTAssertEqual(store.liveTurn?.content, "Hello")

        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-1","turn_id":"turn-1","content":"Hello","reasoning":{"text":"","provenance":"unavailable","thinking_tokens":null},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[],"metrics":{"ttft_ms":null,"total_ms":null,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
            )
        )
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value

        XCTAssertNil(store.liveTurn)
        XCTAssertTrue(store.activeTurns.isEmpty)
    }

    func testToolApprovalGateShowsExactPayloadAndSendsAllowOnce() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("edit the file") }
        _ = await waitUntil { store.isStreaming }

        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        driver.yield(event("turn_started", #"{"run_id":"run-1","turn_id":"turn-1","model_id":"","step":1}"#))
        driver.yield(
            event(
                "tool_approval_required",
                #"{"run_id":"run-1","call_id":"c-2","tool_name":"edit_file","arguments":{"path":"/Users/dev/project/engine/pip_chat/reasoning.py","old_text":"def parse():","new_text":"def parse():\n    return None"},"risk_level":"write","approval_metadata":{},"step":1}"#
            )
        )
        _ = await waitUntil { store.pendingApproval != nil }

        let pending = store.pendingApproval
        XCTAssertEqual(pending?.runId, "run-1")
        XCTAssertEqual(pending?.callId, "c-2")
        XCTAssertEqual(pending?.toolName, "edit_file")
        XCTAssertEqual(pending?.riskLevel, .write)
        let entries = pending?.bannerEntries ?? []
        XCTAssertEqual(entries.map(\.label), ["Path", "Old Text", "New Text"])
        XCTAssertEqual(entries[0].value, "/Users/dev/project/engine/pip_chat/reasoning.py")
        XCTAssertEqual(entries[1].value, "def parse():")
        XCTAssertEqual(entries[2].value, "def parse():\n    return None")

        await store.submitApproval(toolCallId: "c-2", decision: .allowOnce)

        XCTAssertEqual(
            fake.approvals.map { ($0.runId, $0.toolCallId, $0.decision) }.first?.0,
            "run-1"
        )
        XCTAssertEqual(fake.approvals.first?.toolCallId, "c-2")
        XCTAssertEqual(fake.approvals.first?.decision, .allowOnce)
        XCTAssertNil(store.pendingApproval)

        driver.yield(
            event(
                "tool_result",
                #"{"run_id":"run-1","call_id":"c-2","tool_name":"edit_file","output_text":"patched","is_error":false,"duration_ms":12,"approval_status":"allow_once","step":1}"#
            )
        )
        _ = await waitUntil { store.streamingToolCalls.first?.outputText == "patched" }
        XCTAssertEqual(store.streamingToolCalls.first?.approvalStatus, .allowOnce)

        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-1","turn_id":"turn-1","content":"done","reasoning":{"text":"","provenance":"unavailable","thinking_tokens":null},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[{"call_id":"c-2","tool_name":"edit_file","arguments":{"path":"/Users/dev/project/engine/pip_chat/reasoning.py"},"risk_level":"write","approval_status":"allow_once","output_text":"patched","is_error":false,"duration_ms":12}],"metrics":{"ttft_ms":null,"total_ms":null,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
            )
        )
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value

        let assistant = store.selectedThread?.turns.last
        XCTAssertEqual(assistant?.toolCalls.count, 1)
        XCTAssertEqual(assistant?.toolCalls[0].callId, "c-2")
        XCTAssertEqual(assistant?.toolCalls[0].approvalStatus, .allowOnce)
    }

    func testDenyDecisionIsRecorded() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("run the command") }
        _ = await waitUntil { store.isStreaming }

        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        driver.yield(
            event(
                "tool_approval_required",
                #"{"run_id":"run-1","call_id":"c-3","tool_name":"run_shell","arguments":{"command":"rm -rf /tmp/x"},"risk_level":"shell","approval_metadata":{},"step":1}"#
            )
        )
        _ = await waitUntil { store.pendingApproval != nil }

        await store.submitApproval(toolCallId: "c-3", decision: .deny)

        XCTAssertEqual(fake.approvals.first?.decision, .deny)
        XCTAssertNil(store.pendingApproval)

        driver.yield(event("cancelled", #"{"run_id":"run-1","reason":"user"}"#))
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value
    }

    func testStopGenerationSendsCancelForActiveRun() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("hi") }
        _ = await waitUntil { store.isStreaming }
        driver.yield(event("run_started", #"{"run_id":"run-9","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        _ = await waitUntil { store.activeRunId == "run-9" }

        await store.stopGeneration()

        XCTAssertEqual(fake.cancels, ["run-9"])

        driver.yield(event("cancelled", #"{"run_id":"run-9","reason":"user"}"#))
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value

        let last = store.selectedThread?.turns.last
        XCTAssertEqual(last?.status, "cancelled")
    }

    func testErrorEventSetsLastErrorAndCompletesWithErrorStatus() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("hi") }
        _ = await waitUntil { store.isStreaming }
        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        driver.yield(event("content_delta", #"{"run_id":"run-1","text":"partial","step":1}"#))
        driver.yield(event("error", #"{"run_id":"run-1","code":"provider_error","message":"model unavailable","step":1}"#))
        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-1","turn_id":"turn-1","content":"","reasoning":{"text":"","provenance":"unavailable","thinking_tokens":null},"status":"error","stop_reason":"error","steps":1,"tool_calls":[],"metrics":{"ttft_ms":null,"total_ms":null,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
            )
        )
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value

        XCTAssertEqual(store.lastError, "model unavailable")
        XCTAssertEqual(store.selectedThread?.turns.last?.status, "error")
    }

    func testStreamEndingWithoutTerminalEventFinalizesErrorTurn() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { _ in driver.stream }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let task = Task { await store.sendMessage("hi") }
        _ = await waitUntil { store.isStreaming }
        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        driver.yield(event("content_delta", #"{"run_id":"run-1","text":"dangling","step":1}"#))
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value

        XCTAssertNotNil(store.lastError)
        let last = store.selectedThread?.turns.last
        XCTAssertEqual(last?.status, "error")
        XCTAssertEqual(last?.content, "dangling")
    }

    func testTransportFailureDuringStreamFinalizesErrorTurn() async {
        let fake = seededFake(threads: [makeThread()])
        fake.failStreamWith = PipChatAPIError.transport("connection reset")
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.sendMessage("hi")

        XCTAssertFalse(store.isStreaming)
        XCTAssertEqual(store.lastError, "chat daemon transport failure: connection reset")
        XCTAssertEqual(store.selectedThread?.turns.last?.status, "error")
    }

    func testSendMessageWithoutSelectedThreadFailsWithoutStreaming() async {
        let fake = seededFake(threads: [])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.sendMessage("hi")

        XCTAssertFalse(store.isStreaming)
        XCTAssertEqual(store.lastError, "select a thread first")
    }

    func testComposerDraftIsUsedAndCleared() async {
        let fake = seededFake(threads: [makeThread()])
        let driver = ChatStreamDriver()
        fake.streamHandler = { request in
            XCTAssertEqual(request.content, "from the composer")
            return driver.stream
        }
        let store = makeStore(transport: fake)
        await store.bootstrap()

        store.composerDraft = "from the composer"
        let task = Task { await store.sendMessage() }
        _ = await waitUntil { store.isStreaming }
        XCTAssertEqual(store.composerDraft, "")
        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":""}"#))
        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-1","turn_id":"turn-1","content":"ok","reasoning":{"text":"","provenance":"unavailable","thinking_tokens":null},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[],"metrics":{"ttft_ms":null,"total_ms":null,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
            )
        )
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value
    }

    // MARK: - Pane visibility & inspector focus

    func testSidebarAndInspectorVisibilityTransitions() async {
        let store = makeStore(transport: seededFake(threads: [makeThread()]))

        XCTAssertTrue(store.isSidebarVisible)
        // Details (with Context) is shown by default while chatting.
        XCTAssertTrue(store.isInspectorVisible)
        XCTAssertEqual(store.inspectorTab, .context)

        store.toggleSidebar()
        XCTAssertFalse(store.isSidebarVisible)

        store.toggleInspector()
        XCTAssertFalse(store.isInspectorVisible)

        store.toggleInspector()
        XCTAssertTrue(store.isInspectorVisible)

        store.toggleInspector(tab: .tools)
        XCTAssertTrue(store.isInspectorVisible)
        XCTAssertEqual(store.inspectorTab, .tools)

        store.closeInspector()
        XCTAssertFalse(store.isInspectorVisible)
    }

    func testInspectTurnAndToolCallOpenTheRightTab() async {
        let store = makeStore(transport: seededFake(threads: [makeThread()]))

        store.inspectTurn("turn-5", tab: .reasoning)
        XCTAssertTrue(store.isInspectorVisible)
        XCTAssertEqual(store.inspectorTab, .reasoning)
        XCTAssertEqual(store.inspectedTurnId, "turn-5")

        store.inspectToolCall("call-7")
        XCTAssertEqual(store.inspectorTab, .tools)
        XCTAssertEqual(store.inspectedToolCallId, "call-7")

        store.selectInspectorTab(.context)
        XCTAssertEqual(store.inspectorTab, .context)
        XCTAssertTrue(store.isInspectorVisible)
    }

    // MARK: - Workspace, config & policies

    func testSelectWorkspacePatchesSelectedThread() async {
        let fake = seededFake(threads: [makeThread()])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.selectWorkspace(url: URL(fileURLWithPath: "/Users/dev/other"))

        XCTAssertEqual(store.workspacePath, "/Users/dev/other")
        XCTAssertEqual(fake.patches.first?.request.workspacePath, "/Users/dev/other")
        XCTAssertEqual(store.selectedThread?.thread.workspacePath, "/Users/dev/other")
    }

    func testSaveRuntimeConfigPersistsThroughTransport() async {
        let fake = seededFake(threads: [makeThread()])
        let store = makeStore(transport: fake)
        await store.bootstrap()

        let updated = ChatRuntimeConfig(
            providerPreset: .localOllama,
            baseUrl: "",
            allowRemote: false,
            defaultModel: "llama3:8b",
            reasoningEffort: .high,
            temperature: 0.4,
            topP: 0.9,
            maxTokens: 2048,
            maxSteps: 12,
            systemPrompt: "be terse",
            toolPolicies: ["run_shell": .ask]
        )
        let saved = await store.saveRuntimeConfig(updated)

        XCTAssertTrue(saved)
        XCTAssertEqual(fake.savedConfigs.last?.defaultModel, "llama3:8b")
        XCTAssertEqual(store.runtimeConfig?.reasoningEffort, .high)
    }

    func testSetToolPolicyUpdatesCatalogAndConfig() async {
        let fake = seededFake(threads: [makeThread()])
        fake.tools = [
            ChatToolDefinition(
                name: "run_shell",
                description: "run",
                riskLevel: .shell,
                policy: .ask,
                parameters: [:]
            )
        ]
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.setToolPolicy(name: "run_shell", policy: .disabled)

        XCTAssertEqual(fake.policyUpdates.first?.name, "run_shell")
        XCTAssertEqual(fake.policyUpdates.first?.policy, .disabled)
        XCTAssertEqual(store.runtimeConfig?.toolPolicies["run_shell"], .disabled)
    }

    // MARK: - API key handling (Keychain only)

    func testAPIKeyLivesOnlyInSecretStore() async {
        let secrets = FakeChatSecrets()
        let fake = seededFake(threads: [makeThread()])
        let store = makeStore(transport: fake, secrets: secrets)
        await store.bootstrap()

        XCTAssertFalse(store.apiKeySaved)
        XCTAssertNil(store.apiKeyIfRemoteEnabled())

        store.saveAPIKey("sk-invented-secret")

        XCTAssertTrue(store.apiKeySaved)
        XCTAssertEqual(secrets.secret, "sk-invented-secret")
        // Loopback providers never receive the key.
        XCTAssertNil(store.apiKeyIfRemoteEnabled())

        var remoteConfig = fake.config
        remoteConfig.allowRemote = true
        _ = await store.saveRuntimeConfig(remoteConfig)

        XCTAssertEqual(store.apiKeyIfRemoteEnabled(), "sk-invented-secret")

        store.clearAPIKey()

        XCTAssertFalse(store.apiKeySaved)
        XCTAssertNil(secrets.secret)
        XCTAssertNil(store.apiKeyIfRemoteEnabled())
    }

    func testRefreshModelsAutoSelectsFirstDiscoveredModelWhenUnset() async {
        let fake = seededFake(threads: [makeThread()])
        fake.config.defaultModel = ""
        fake.models = []
        let store = makeStore(transport: fake)
        await store.bootstrap()
        XCTAssertEqual(store.selectedModel, "")

        fake.models = ["gemma4:latest", "qwen3-coder:latest"]
        await store.refreshModels()

        XCTAssertEqual(store.availableModels, ["gemma4:latest", "qwen3-coder:latest"])
        XCTAssertEqual(store.selectedModel, "gemma4:latest")
        XCTAssertNil(store.lastError)
    }

    func testSendMessageAutoDiscoversModelWhenInitiallyUnset() async {
        let fake = seededFake(threads: [makeThread()])
        fake.config.defaultModel = ""
        fake.models = []
        var capturedModelId: String?
        let driver = ChatStreamDriver()
        fake.streamHandler = { request in
            capturedModelId = request.modelId
            return driver.stream
        }
        let store = makeStore(transport: fake)
        await store.bootstrap()
        XCTAssertEqual(store.selectedModel, "")

        // Simulate Ollama starting after Pip launched.
        fake.models = ["gemma4:12b-mlx", "gemma4:26b"]
        let task = Task { await store.sendMessage("hello") }
        _ = await waitUntil { store.isStreaming }
        driver.yield(event("run_started", #"{"run_id":"run-1","thread_id":"t1","turn_id":"turn-1","model_id":"gemma4:12b-mlx"}"#))
        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-1","turn_id":"turn-1","content":"hi","reasoning":{"text":"","provenance":"unavailable","thinking_tokens":null},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[],"metrics":{"ttft_ms":null,"total_ms":null,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
            )
        )
        driver.finish()
        _ = await waitUntil { !store.isStreaming }
        await task.value

        XCTAssertEqual(capturedModelId, "gemma4:12b-mlx")
        XCTAssertEqual(store.selectedModel, "gemma4:12b-mlx")
        XCTAssertEqual(store.availableModels, ["gemma4:12b-mlx", "gemma4:26b"])
        XCTAssertNil(store.lastError)
    }

    func testSelectModelPersistsDefaultModelInConfig() async {
        let fake = seededFake(threads: [makeThread()])
        fake.config.defaultModel = "gemma4:12b-mlx"
        fake.models = ["gemma4:12b-mlx", "gemma4:26b"]
        let store = makeStore(transport: fake)
        await store.bootstrap()

        await store.selectModel("gemma4:26b")

        XCTAssertEqual(store.selectedModel, "gemma4:26b")
        XCTAssertEqual(store.runtimeConfig?.defaultModel, "gemma4:26b")
        XCTAssertEqual(fake.config.defaultModel, "gemma4:26b")
    }

    func testFetchModelsForDraftPresetDoesNotMutateActiveChatSelection() async throws {
        let fake = seededFake(threads: [makeThread()])
        fake.config.providerPreset = .localOllama
        fake.config.defaultModel = "gemma4:12b-mlx"
        fake.models = ["gemma4:12b-mlx"]
        let store = makeStore(transport: fake)
        await store.bootstrap()

        fake.models = ["mlx-community/Qwen3.5-4B-4bit"]
        let preview = try await store.fetchModels(preset: .mlxLocal, baseURL: nil)

        XCTAssertEqual(preview, ["mlx-community/Qwen3.5-4B-4bit"])
        XCTAssertEqual(store.selectedModel, "gemma4:12b-mlx")
        XCTAssertEqual(store.availableModels, ["gemma4:12b-mlx"])
    }

    func testSendFromComposerAutoCreatesThreadWhenEmpty() async {
        let fake = seededFake(threads: [])
        fake.models = ["gemma4:latest"]
        let driver = ChatStreamDriver()
        fake.streamHandler = { request in
            XCTAssertEqual(request.content, "hello from empty state")
            return driver.stream
        }
        let store = makeStore(transport: fake)
        await store.bootstrap()
        XCTAssertNil(store.selectedThreadId)

        store.composerDraft = "hello from empty state"
        let task = Task { await store.sendFromComposer() }
        _ = await waitUntil { store.isStreaming }
        XCTAssertNotNil(store.selectedThreadId)

        driver.yield(event("run_started", #"{"run_id":"run-auto","thread_id":"t-new","turn_id":"turn-1","model_id":"gemma4:latest"}"#))
        driver.yield(
            event(
                "turn_completed",
                #"{"run_id":"run-auto","turn_id":"turn-1","content":"hi!","reasoning":{"text":"","provenance":"unavailable","thinking_tokens":null},"status":"completed","stop_reason":"completed","steps":1,"tool_calls":[],"metrics":{"ttft_ms":10,"total_ms":20,"prompt_tokens":null,"completion_tokens":null,"thinking_tokens":null}}"#
            )
        )
        driver.finish()
        await task.value

        XCTAssertFalse(store.isStreaming)
        XCTAssertNil(store.lastError)
        XCTAssertEqual(store.threads.count, 1)
    }

    func testRefreshThreadsSyncsSelectedThreadTitle() async {
        let initial = makeThread(id: "t1", title: "New chat")
        let fake = seededFake(threads: [initial])
        let store = makeStore(transport: fake)
        await store.bootstrap()
        XCTAssertEqual(store.selectedThread?.thread.title, "New chat")

        fake.threads = [makeThread(id: "t1", title: "Auto-derived title")]
        await store.refreshThreads()
        XCTAssertEqual(store.selectedThread?.thread.title, "Auto-derived title")
    }
}
