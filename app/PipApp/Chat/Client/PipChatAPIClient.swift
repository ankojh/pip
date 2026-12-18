// Pip v2 · Chat·3 HTTP + SSE streaming client.
//
// `PipChatTransport` is the seam the app and its unit tests share: the shipped
// `PipChatHTTPClient` speaks loopback HTTP to `python -m pip_chat.daemon` with
// the per-launch `X-Pip-Token`, while tests inject deterministic fakes that
// never spawn Python. Remote API keys are fetched on demand through
// `ChatSecretStoring` (macOS Keychain in production) and sent only as the
// per-request `X-Pip-Api-Key` header — never persisted here.

import Foundation

// MARK: - Shared daemon endpoint config

/// Loopback origin and per-launch bearer token shared by `PipChatHTTPClient`
/// and `PipLabsAPIClient`.
public struct DaemonEndpointConfig: Equatable, Sendable {
    public let baseURL: URL
    public let token: String

    public init(baseURL: URL, token: String) {
        self.baseURL = baseURL
        self.token = token
    }
}

// MARK: - Errors

public enum PipChatAPIError: Error, Equatable, CustomStringConvertible {
    case notConnected
    case invalidResponse
    case http(status: Int, code: String, message: String)
    case decoding(String)
    case transport(String)
    case streamEndedWithoutTerminalEvent

    public var description: String {
        switch self {
        case .notConnected:
            return "chat daemon is not connected"
        case .invalidResponse:
            return "chat daemon returned an invalid response"
        case .http(let status, let code, let message):
            return "chat daemon error \(status) (\(code)): \(message)"
        case .decoding(let detail):
            return "could not decode chat daemon response: \(detail)"
        case .transport(let detail):
            return "chat daemon transport failure: \(detail)"
        case .streamEndedWithoutTerminalEvent:
            return "chat stream ended without a terminal event"
        }
    }
}

// MARK: - Secret storage seam

/// The on-demand API-key seam. The production implementation reads and writes the
/// macOS Keychain through `KeychainSecretStore`; tests inject an in-memory fake
/// so no Keychain entry is ever touched.
public protocol ChatSecretStoring: AnyObject {
    func load() throws -> String?
    func store(_ secret: String) throws
    func delete() throws
}

/// Keychain-backed provider API key storage (macOS only). The key lives under a
/// dedicated service/account pair and never crosses into SQLite, preferences or
/// logs.
public final class PipChatKeychainSecretStore: ChatSecretStoring {
    public static let service = "ai.pip.chat-credentials"
    public static let account = "openai-compatible"

    private let keychain = KeychainSecretStore(service: PipChatKeychainSecretStore.service)

    public init() {}

    public func load() throws -> String? {
        try keychain.readSecret(account: PipChatKeychainSecretStore.account)
    }

    public func store(_ secret: String) throws {
        try keychain.storeSecret(secret, account: PipChatKeychainSecretStore.account)
    }

    public func delete() throws {
        try keychain.deleteSecret(account: PipChatKeychainSecretStore.account)
    }
}

// MARK: - Transport protocol

/// Every call the chat store makes against the local daemon. Protocol-backed so
/// `PipChatStoreTests` runs against a deterministic fake.
public protocol PipChatTransport: AnyObject {
    func health() async throws -> ChatHealth
    func listModels() async throws -> ChatModelsResponse
    func listModels(
        preset: ChatProviderPreset?,
        baseURL: String?
    ) async throws -> ChatModelsResponse
    func fetchConfig() async throws -> ChatRuntimeConfig
    func saveConfig(_ config: ChatRuntimeConfig) async throws -> ChatRuntimeConfig
    func listTools() async throws -> [ChatToolDefinition]
    func updateToolPolicy(
        toolName: String,
        policy: ChatToolPolicy
    ) async throws -> [ChatToolDefinition]
    func listThreads(search: String?) async throws -> [ChatThread]
    func loadThread(id: String) async throws -> ChatThreadDetail
    func exportThread(id: String, format: String) async throws -> Data
    func createThread(_ request: ChatThreadCreateRequest) async throws -> ChatThread
    func patchThread(id: String, request: ChatThreadPatchRequest) async throws -> ChatThread
    func updateThreadRag(id: String, config: ThreadRagConfig) async throws -> ChatThread
    func deleteThread(id: String) async throws
    func forkThread(id: String, fromTurnId: String) async throws -> ChatThread
    /// What the next message in this thread would send to the model.
    func threadContext(id: String) async throws -> ChatContextPreview
    /// Fork with options (e.g. before a message, with a title).
    func forkThread(id: String, request: ChatForkRequest) async throws -> ChatThread
    /// Change what the model receives for one earlier turn.
    func patchTurnContext(threadId: String, turnId: String, request: ChatTurnContextPatchRequest) async throws -> ChatTurn
    func streamMessage(
        threadId: String,
        request: ChatSendMessageRequest
    ) -> AsyncThrowingStream<ChatStreamEvent, Error>
    func approve(runId: String, toolCallId: String, decision: ChatApprovalDecision) async throws
    func cancel(runId: String) async throws
}

public extension PipChatTransport {
    func threadContext(id: String) async throws -> ChatContextPreview {
        throw PipChatAPIError.notConnected
    }

    func forkThread(id: String, request: ChatForkRequest) async throws -> ChatThread {
        throw PipChatAPIError.notConnected
    }

    func patchTurnContext(threadId: String, turnId: String, request: ChatTurnContextPatchRequest) async throws -> ChatTurn {
        throw PipChatAPIError.notConnected
    }

    func listModels(
        preset: ChatProviderPreset?,
        baseURL: String? = nil
    ) async throws -> ChatModelsResponse {
        try await listModels()
    }

    func updateThreadRag(id: String, config: ThreadRagConfig) async throws -> ChatThread {
        try await patchThread(id: id, request: ChatThreadPatchRequest(ragConfig: config))
    }
}

// MARK: - HTTP client

/// The real loopback transport. `apiKeyProvider` is consulted per request and
/// only ever when the caller opts into a remote provider.
public final class PipChatHTTPClient: PipChatTransport {
    public let endpointConfig: DaemonEndpointConfig
    private var baseURL: URL { endpointConfig.baseURL }
    private var token: String { endpointConfig.token }
    private let session: URLSession
    private let apiKeyProvider: () -> String?

    public init(
        endpoint: DaemonEndpointConfig,
        apiKeyProvider: @escaping () -> String? = { nil },
        session: URLSession = .shared
    ) {
        self.endpointConfig = endpoint
        self.apiKeyProvider = apiKeyProvider
        self.session = session
    }

    public convenience init(
        baseURL: URL,
        token: String,
        apiKeyProvider: @escaping () -> String? = { nil },
        session: URLSession = .shared
    ) {
        self.init(
            endpoint: DaemonEndpointConfig(baseURL: baseURL, token: token),
            apiKeyProvider: apiKeyProvider,
            session: session
        )
    }

    // MARK: Transport

    public func health() async throws -> ChatHealth {
        try await get("/health")
    }

    public func listModels() async throws -> ChatModelsResponse {
        try await get("/models")
    }

    public func listModels(
        preset: ChatProviderPreset?,
        baseURL: String? = nil
    ) async throws -> ChatModelsResponse {
        guard preset != nil || (baseURL != nil && !(baseURL?.isEmpty ?? true)) else {
            return try await listModels()
        }
        var items: [URLQueryItem] = []
        if let preset {
            items.append(URLQueryItem(name: "preset", value: preset.rawValue))
        }
        if let baseURL, !baseURL.isEmpty, preset != .mlxLocal {
            items.append(URLQueryItem(name: "base_url", value: baseURL))
        }
        var components = URLComponents()
        components.path = "/v1/models"
        components.queryItems = items.isEmpty ? nil : items
        let path = components.string ?? "/v1/models"
        return try await get(path)
    }

    public func fetchConfig() async throws -> ChatRuntimeConfig {
        try await get("/config")
    }

    public func saveConfig(_ config: ChatRuntimeConfig) async throws -> ChatRuntimeConfig {
        try await put("/config", body: config)
    }

    public func listTools() async throws -> [ChatToolDefinition] {
        let response: ChatToolListResponse = try await get("/tools")
        return response.tools
    }

    public func updateToolPolicy(
        toolName: String,
        policy: ChatToolPolicy
    ) async throws -> [ChatToolDefinition] {
        let response: ChatToolListResponse = try await put(
            "/tools/policy",
            body: ChatToolPolicyUpdateRequest(toolName: toolName, policy: policy)
        )
        return response.tools
    }

    public func listThreads(search: String?) async throws -> [ChatThread] {
        var path = "/threads"
        if let search, !search.isEmpty {
            path += "?q=\(percentEncoded(search))"
        }
        let response: ChatThreadListResponse = try await get(path)
        return response.threads
    }

    public func loadThread(id: String) async throws -> ChatThreadDetail {
        try await get("/threads/\(percentEncoded(id))")
    }

    public func exportThread(id: String, format: String) async throws -> Data {
        let (data, _) = try await request(
            method: "GET",
            path: "/threads/\(percentEncoded(id))/export?format=\(percentEncoded(format))",
            body: nil as Data?
        )
        return data
    }

    public func createThread(_ request: ChatThreadCreateRequest) async throws -> ChatThread {
        try await post("/threads", body: request)
    }

    public func patchThread(id: String, request: ChatThreadPatchRequest) async throws -> ChatThread {
        try await patch("/threads/\(percentEncoded(id))", body: request)
    }

    public func updateThreadRag(id: String, config: ThreadRagConfig) async throws -> ChatThread {
        try await patch("/threads/\(percentEncoded(id))/rag", body: config)
    }

    public func deleteThread(id: String) async throws {
        _ = try await request(
            method: "DELETE",
            path: "/threads/\(percentEncoded(id))",
            body: nil as Data?
        )
    }

    public func forkThread(id: String, fromTurnId: String) async throws -> ChatThread {
        try await post("/threads/\(percentEncoded(id))/fork", body: ChatForkRequest(fromTurnId: fromTurnId))
    }

    public func patchTurnContext(threadId: String, turnId: String, request: ChatTurnContextPatchRequest) async throws -> ChatTurn {
        try await patch(
            "/threads/\(percentEncoded(threadId))/turns/\(percentEncoded(turnId))/context",
            body: request
        )
    }

    public func forkThread(id: String, request: ChatForkRequest) async throws -> ChatThread {
        try await post("/threads/\(percentEncoded(id))/fork", body: request)
    }

    public func threadContext(id: String) async throws -> ChatContextPreview {
        try await get("/threads/\(percentEncoded(id))/context")
    }

    public func streamMessage(
        threadId: String,
        request: ChatSendMessageRequest
    ) -> AsyncThrowingStream<ChatStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let urlRequest = try self.makeRequest(
                        method: "POST",
                        path: "/threads/\(self.percentEncoded(threadId))/messages",
                        body: request
                    )
                    let (bytes, response) = try await self.session.bytes(for: urlRequest)
                    guard let http = response as? HTTPURLResponse else {
                        throw PipChatAPIError.invalidResponse
                    }
                    guard http.statusCode == 200 else {
                        var errorBody = Data()
                        for try await byte in bytes.prefix(64 * 1024) {
                            errorBody.append(byte)
                        }
                        throw self.errorFor(status: http.statusCode, body: errorBody)
                    }
                    var parser = PipSSEParser()
                    var line = Data()
                    for try await byte in bytes {
                        line.append(byte)
                        if byte == 0x0A {
                            for frame in parser.consume(line) {
                                if let event = ChatStreamEvent.decode(
                                    eventName: frame.event,
                                    data: frame.data
                                ) {
                                    continuation.yield(event)
                                }
                            }
                            line.removeAll(keepingCapacity: true)
                        }
                    }
                    for frame in parser.consume(line) + parser.finish() {
                        if let event = ChatStreamEvent.decode(
                            eventName: frame.event,
                            data: frame.data
                        ) {
                            continuation.yield(event)
                        }
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    public func approve(
        runId: String,
        toolCallId: String,
        decision: ChatApprovalDecision
    ) async throws {
        let _: ChatEmpty = try await post(
            "/runs/\(percentEncoded(runId))/approve",
            body: ChatApprovalRequest(toolCallId: toolCallId, decision: decision)
        )
    }

    public func cancel(runId: String) async throws {
        _ = try await request(
            method: "POST",
            path: "/runs/\(percentEncoded(runId))/cancel",
            body: Data("{}".utf8)
        )
    }

    // MARK: - Private plumbing

    /// Decodable sink for endpoints whose JSON body carries no client state.
    private struct ChatEmpty: Decodable {}

    private func get<T: Decodable>(_ path: String) async throws -> T {
        let (data, _) = try await request(method: "GET", path: path, body: nil)
        return try decodeResponse(T.self, from: data)
    }

    private func post<T: Decodable>(_ path: String, body: some Encodable) async throws -> T {
        try await requestDecoded(method: "POST", path: path, body: body)
    }

    private func put<T: Decodable>(_ path: String, body: some Encodable) async throws -> T {
        try await requestDecoded(method: "PUT", path: path, body: body)
    }

    private func patch<T: Decodable>(_ path: String, body: some Encodable) async throws -> T {
        try await requestDecoded(method: "PATCH", path: path, body: body)
    }

    private func requestDecoded<T: Decodable>(
        method: String,
        path: String,
        body: some Encodable
    ) async throws -> T {
        let encoded = try ChatJSON.encoder().encode(body)
        let (data, _) = try await request(method: method, path: path, body: encoded)
        return try decodeResponse(T.self, from: data)
    }

    private func decodeResponse<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try ChatJSON.decoder().decode(type, from: data)
        } catch {
            throw PipChatAPIError.decoding(String(describing: error))
        }
    }

    private func request(
        method: String,
        path: String,
        body: Data?
    ) async throws -> (Data, HTTPURLResponse) {
        let urlRequest = try makeRawRequest(method: method, path: path, body: body)
        let (data, response) = try await session.data(for: urlRequest)
        guard let http = response as? HTTPURLResponse else {
            throw PipChatAPIError.invalidResponse
        }
        guard (200..<300).contains(http.statusCode) else {
            throw errorFor(status: http.statusCode, body: data)
        }
        return (data, http)
    }

    private func makeRequest<T: Encodable>(
        method: String,
        path: String,
        body: T
    ) throws -> URLRequest {
        let data = try ChatJSON.encoder().encode(body)
        return try makeRawRequest(method: method, path: path, body: data)
    }

    private func makeRawRequest(method: String, path: String, body: Data?) throws -> URLRequest {
        guard let url = URL(string: path, relativeTo: baseURL)?.absoluteURL else {
            throw PipChatAPIError.invalidResponse
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.timeoutInterval = 120
        if body != nil {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        }
        request.setValue(token, forHTTPHeaderField: "X-Pip-Token")
        if let apiKey = apiKeyProvider(), !apiKey.isEmpty {
            request.setValue(apiKey, forHTTPHeaderField: "X-Pip-Api-Key")
        }
        request.httpBody = body
        return request
    }

    private func errorFor(status: Int, body: Data) -> PipChatAPIError {
        struct ErrorEnvelope: Decodable {
            let error: ErrorBody

            struct ErrorBody: Decodable {
                let code: String?
                let message: String?
            }
        }
        if let envelope = try? ChatJSON.decoder().decode(ErrorEnvelope.self, from: body) {
            return .http(
                status: status,
                code: envelope.error.code ?? "http_error",
                message: envelope.error.message ?? HTTPURLResponse.localizedString(
                    forStatusCode: status
                )
            )
        }
        return .http(
            status: status,
            code: "http_error",
            message: HTTPURLResponse.localizedString(forStatusCode: status)
        )
    }

    private func percentEncoded(_ component: String) -> String {
        component.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? component
    }
}
