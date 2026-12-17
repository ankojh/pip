// Pip v2 · P3·1 Live Decoder Lab tests.
//
// Fully offline: a private `URLProtocol` stub drives `PipLabsAPIClient`, and a
// hand-written `PipLabsTransport` mock drives `PipDecoderLabStore`. No window,
// daemon, Python process, network or Keychain is touched, so a green run is
// synthetic fixture evidence only — never a live MLX or native GUI result.

import Foundation
import PipSchema
import XCTest

@testable import PipShell

// MARK: - Isolated URLProtocol stub

private struct DecoderLabStubResponse {
    let statusCode: Int
    let headers: [String: String]
    let data: Data

    init(statusCode: Int = 200, json: Any) {
        self.statusCode = statusCode
        self.headers = ["Content-Type": "application/json"]
        self.data = (try? JSONSerialization.data(withJSONObject: json)) ?? Data()
    }

    init(statusCode: Int = 200, rawJSON: String) {
        self.statusCode = statusCode
        self.headers = ["Content-Type": "application/json"]
        self.data = Data(rawJSON.utf8)
    }
}

private final class DecoderLabStubURLProtocol: URLProtocol {
    static let lock = NSLock()
    static var handler: ((URLRequest, Data?) throws -> DecoderLabStubResponse)?

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        Self.lock.lock()
        let current = Self.handler
        Self.lock.unlock()
        guard let current else {
            client?.urlProtocol(self, didFailWithError: URLError(.unknown))
            return
        }
        let body = Self.readBody(from: request)
        do {
            let stub = try current(request, body)
            let response = HTTPURLResponse(
                url: request.url!,
                statusCode: stub.statusCode,
                httpVersion: "HTTP/1.1",
                headerFields: stub.headers
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            if !stub.data.isEmpty { client?.urlProtocol(self, didLoad: stub.data) }
            client?.urlProtocolDidFinishLoading(self)
        } catch {
            client?.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {}

    private static func readBody(from request: URLRequest) -> Data? {
        if let body = request.httpBody { return body }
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

// MARK: - Fixtures

private let dlTokenSteps: [(id: Int, text: String)] = [
    (123, "{"), (34, "\""), (99, "c"), (105, "i"),
]

private func dlCandidate(
    _ id: Int,
    _ text: String,
    logit: Double = 2.0,
    probability: Double = 0.5,
    eliminatedBy: String? = nil,
    finalProbability: Double? = nil
) -> LabDecoderCandidate {
    LabDecoderCandidate(
        tokenId: id,
        text: text,
        logit: logit,
        logprob: log(probability),
        probability: probability,
        eliminatedBy: eliminatedBy,
        finalProbability: finalProbability
    )
}

private func dlStage(_ name: String, masked: Int, newly: Int, top: [LabDecoderCandidate]) -> LabDecoderStageTrace {
    LabDecoderStageTrace(
        name: name,
        maskedCount: masked,
        newlyMasked: newly,
        allowedCount: 283 - masked,
        entropyNats: 1.0,
        entropyBits: 1.4427,
        top: top,
        chosenProbability: 0.5,
        chosenRank: 1
    )
}

private func dlStep(_ index: Int, token: Int, text: String) -> LabDecoderStep {
    LabDecoderStep(
        index: index,
        position: 10 + index,
        tokenId: token,
        tokenText: text,
        logprob: -0.7,
        probability: 0.5,
        rawLogprob: -0.9,
        rawProbability: 0.4,
        rawRank: 1,
        rawEntropyNats: 1.0,
        rawEntropyBits: 1.4427,
        rawTop: [
            dlCandidate(token, text, finalProbability: 0.5),
            dlCandidate(7, "x", eliminatedBy: "top_p", finalProbability: 0.0),
        ],
        stages: [
            dlStage("raw_logits", masked: 0, newly: 0, top: [dlCandidate(token, text)]),
            dlStage("temperature", masked: 0, newly: 0, top: [dlCandidate(token, text)]),
        ]
    )
}

private func dlEcho(_ name: String, enabled: Bool = true, params: [String: JSONValue] = [:]) -> LabDecoderProcessorEcho {
    LabDecoderProcessorEcho(name: name, enabled: enabled, params: params)
}

private func dlProbe(constrainedDemonstrated: Bool = false) -> LabDecoderProbe {
    let speculativeReason = "No pinned draft model is loaded in the MLX worker."
    return LabDecoderProbe(
        backend: "mlx",
        rawLogits: LabDecoderCapabilityFlag(supported: true, demonstrated: true, detail: "hook"),
        constrainedLogits: LabDecoderCapabilityFlag(
            supported: true, demonstrated: constrainedDemonstrated, detail: "mask"
        ),
        tokenLogprobs: LabDecoderCapabilityFlag(supported: true, demonstrated: true),
        kvCacheEdit: LabDecoderCapabilityFlag(
            supported: false, demonstrated: false, reason: "KV edits stay on the NumPy reference lab."
        ),
        speculativeDraftVerify: LabDecoderCapabilityFlag(
            supported: false, demonstrated: false, reason: speculativeReason
        ),
        kvCacheTrimmable: true,
        cacheClasses: ["KVCache"]
    )
}

private func dlResponse(
    provenance: String = "live_mlx",
    seed: Int = 7,
    modelId: String = "mlx-community/test-4bit",
    tokens: [(id: Int, text: String)] = dlTokenSteps,
    processors: [LabDecoderProcessorEcho] = [dlEcho("temperature", params: ["value": .double(0.7)])],
    grammar: LabDecoderGrammarResult? = nil,
    probe: LabDecoderProbe? = dlProbe()
) -> LabDecoderTraceResponse {
    LabDecoderTraceResponse(
        provenance: provenance,
        backend: provenance == "live_mlx" ? "mlx" : "fake",
        evidence: provenance == "live_mlx" ? "real_model" : "synthetic_fixture",
        modelId: modelId,
        seed: seed,
        maxNewTokens: 48,
        processors: processors,
        stageOrder: ["raw_logits"] + processors.filter(\.enabled).map(\.name),
        vocabSize: 283,
        eosTokenIds: [276],
        promptTokenCount: 12,
        generatedTokenIds: tokens.map(\.id),
        generatedText: tokens.map(\.text).joined(),
        finishReason: "eos",
        steps: tokens.enumerated().map { dlStep($0.offset, token: $0.element.id, text: $0.element.text) },
        grammar: grammar,
        probe: probe
    )
}

/// A realistic snake_case wire fixture shaped like the Python trace payload.
private let dlWireJSON = """
{
  "api_version": "p3.1.mlx-decoder-trace.v1",
  "provenance": "live_mlx",
  "backend": "mlx",
  "evidence": "real_model",
  "model_id": "mlx-community/test-4bit",
  "adapter_path": null,
  "adapter_scale": null,
  "seed": 7,
  "sampler": "gumbel_max.pcg64.v1",
  "max_new_tokens": 48,
  "top_k_trace": 5,
  "processors": [
    {"name": "logit_bias", "enabled": true, "params": {"biases": {"34": -100.0}}},
    {"name": "grammar", "enabled": true, "params": {"json_schema": {"type": "object", "additionalProperties": false}}},
    {"name": "temperature", "enabled": true, "params": {"value": 0.7}},
    {"name": "top_p", "enabled": false, "params": {"p": 0.95}}
  ],
  "stage_order": ["raw_logits", "logit_bias", "grammar", "temperature"],
  "vocab_size": 151936,
  "eos_token_ids": [151645],
  "prompt_token_count": 21,
  "chat_template_applied": true,
  "generated_token_ids": [123, 34],
  "generated_text": "{\\"",
  "finish_reason": "length",
  "failure_reason": null,
  "step_count": 2,
  "steps": [
    {
      "index": 0,
      "position": 21,
      "token_id": 123,
      "token_text": "{",
      "is_eos": false,
      "logprob": -0.105,
      "probability": 0.9,
      "raw_logprob": -2.3,
      "raw_probability": 0.1,
      "raw_rank": 3,
      "raw_entropy_nats": 3.2,
      "raw_entropy_bits": 4.6,
      "final_entropy_nats": 0.3,
      "final_entropy_bits": 0.43,
      "final_allowed_count": 2,
      "final_masked_count": 151934,
      "grammar_allowed_count": 4,
      "grammar_masked_count": 151932,
      "raw_top": [
        {"token_id": 785, "text": "The", "logit": 9.5, "logprob": -0.4, "probability": 0.67,
         "eliminated_by": "grammar", "final_probability": 0.0, "final_logit": null},
        {"token_id": 123, "text": "{", "logit": 7.1, "logprob": -2.3, "probability": 0.1,
         "eliminated_by": null, "final_probability": 0.9, "final_logit": 10.1}
      ],
      "stages": [
        {"name": "raw_logits", "masked_count": 0, "newly_masked": 0, "allowed_count": 151936,
         "entropy_nats": 3.2, "entropy_bits": 4.6,
         "top": [{"token_id": 785, "text": "The", "logit": 9.5, "logprob": -0.4, "probability": 0.67}],
         "chosen_probability": 0.1, "chosen_rank": 3},
        {"name": "grammar", "masked_count": 151932, "newly_masked": 151932, "allowed_count": 4,
         "entropy_nats": 0.3, "entropy_bits": 0.43,
         "top": [{"token_id": 123, "text": "{", "logit": 7.1, "logprob": -0.1, "probability": 0.9}],
         "chosen_probability": 0.9, "chosen_rank": 1,
         "grammar_allowed_count": 4, "grammar_masked_count": 151932}
      ],
      "failure_reason": null
    },
    {
      "index": 1,
      "position": 22,
      "token_id": 34,
      "token_text": "\\"",
      "is_eos": false,
      "logprob": -0.01,
      "probability": 0.99,
      "raw_logprob": -0.5,
      "raw_probability": 0.6,
      "raw_rank": 1,
      "raw_top": [],
      "stages": []
    }
  ],
  "grammar": {
    "dialect": "pip_core.models.grammar.json-schema-subset.v1",
    "schema_sha256": "abc123",
    "grammar_complete": false,
    "json_parse_ok": false,
    "valid": false,
    "errors": ["json_parse_error: Unterminated string at char 2"],
    "masked_counts": [151932, null, 151900]
  },
  "timing": {"total_ms": 812.5, "ttft_ms": 120.25, "decode_tokens_per_s": 31.5, "overflow_lookahead_calls": 1},
  "memory": {"active_bytes": 1, "peak_bytes": 2, "cache_bytes": 3},
  "probe": {
    "backend": "mlx",
    "raw_logits": {"supported": true, "demonstrated": true, "detail": "hook"},
    "constrained_logits": {"supported": true, "demonstrated": true, "detail": "mask"},
    "token_logprobs": {"supported": true, "demonstrated": true, "detail": "lp"},
    "kv_cache_edit": {"supported": false, "demonstrated": false, "reason": "no KV edits on the live path"},
    "speculative_draft_verify": {"supported": false, "demonstrated": false, "reason": "no pinned draft model"},
    "kv_cache_trimmable": true,
    "cache_classes": ["KVCache"]
  },
  "margin_disclaimer": "Token-probability margin measures model preference only.",
  "lease": {"lease_id": "lease-1", "estimated_bytes": 4096, "evicted_ollama_models": []}
}
"""

// MARK: - Mock transport

private final class MockDecoderTransport: PipLabsTransport {
    var requests: [LabDecoderTraceRequest] = []
    var responses: [LabDecoderTraceResponse] = []
    var failure: Error?

    func fetchCapabilities() async throws -> LabCapabilities {
        LabCapabilities(
            activeProvider: ChatProviderPreset.mlxLocal.rawValue,
            providerKind: "mlx",
            activeModel: "mlx-community/test-4bit",
            mlxInstalled: true,
            whiteboxSupported: true,
            loraSupported: true,
            provenance: .liveMLX
        )
    }

    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }

    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        LabJobRecord(id: id, kind: "decoder", title: "Decoder", status: .cancelled)
    }

    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        AsyncThrowingStream { $0.finish() }
    }

    func traceDecoder(_ request: LabDecoderTraceRequest) async throws -> LabDecoderTraceResponse {
        requests.append(request)
        if let failure { throw failure }
        guard !responses.isEmpty else { throw PipChatAPIError.invalidResponse }
        return responses.removeFirst()
    }
}

private func dlJSONObject(_ data: Data) throws -> [String: Any] {
    try XCTUnwrap(try JSONSerialization.jsonObject(with: data) as? [String: Any])
}

// MARK: - Client tests

final class PipDecoderLabLiveClientTests: XCTestCase {
    private struct Captured {
        let method: String
        let path: String
        let authorization: String?
        let pipToken: String?
        let contentType: String?
        let rawBody: Data?
        let body: [String: Any]?
    }

    private var captured: [Captured] = []

    override func tearDown() {
        DecoderLabStubURLProtocol.lock.lock()
        DecoderLabStubURLProtocol.handler = nil
        DecoderLabStubURLProtocol.lock.unlock()
        super.tearDown()
    }

    private func makeClient() -> PipLabsAPIClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [DecoderLabStubURLProtocol.self]
        return PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:59998")!,
            token: "tok-decoder",
            session: URLSession(configuration: config)
        )
    }

    private func stub(_ respond: @escaping (Captured) throws -> DecoderLabStubResponse) {
        captured = []
        DecoderLabStubURLProtocol.lock.lock()
        DecoderLabStubURLProtocol.handler = { [unowned self] request, body in
            let item = Captured(
                method: request.httpMethod ?? "",
                path: request.url?.path ?? "",
                authorization: request.value(forHTTPHeaderField: "Authorization"),
                pipToken: request.value(forHTTPHeaderField: "X-Pip-Token"),
                contentType: request.value(forHTTPHeaderField: "Content-Type"),
                rawBody: body,
                body: body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            )
            self.captured.append(item)
            return try respond(item)
        }
        DecoderLabStubURLProtocol.lock.unlock()
    }

    private func richRequest() throws -> LabDecoderTraceRequest {
        let schema = try PipDecoderLabStoreSchemaHelper.parse("""
        {"type": "object", "additionalProperties": false, "required": ["is_capital"],
         "properties": {"is_capital": {"type": "boolean"}}}
        """)
        return LabDecoderTraceRequest(
            modelId: "mlx-community/test-4bit",
            prompt: "Describe Paris.",
            systemPrompt: "Be terse.",
            useChatTemplate: true,
            enableThinking: false,
            seed: 7,
            maxNewTokens: 24,
            topKTrace: 5,
            processors: [
                LabDecoderProcessorSpec(name: .repetitionPenalty, enabled: true, penalty: 1.2, contextSize: 32),
                LabDecoderProcessorSpec(name: .logitBias, enabled: true, biases: ["34": -100.0, "1234": 2.5]),
                LabDecoderProcessorSpec(name: .grammar, enabled: true, jsonSchema: schema),
                LabDecoderProcessorSpec(name: .temperature, enabled: true, value: 0.7),
                LabDecoderProcessorSpec(name: .topK, enabled: false, k: 40),
            ]
        )
    }

    func testTraceDecoderPostsToDecoderRouteWithBothAuthHeaders() async throws {
        stub { _ in DecoderLabStubResponse(rawJSON: dlWireJSON) }
        let client = makeClient()

        _ = try await client.traceDecoder(try richRequest())

        XCTAssertEqual(captured.count, 1)
        let call = try XCTUnwrap(captured.first)
        XCTAssertEqual(call.method, "POST")
        XCTAssertEqual(call.path, "/v1/labs/decoder/trace")
        XCTAssertEqual(call.authorization, "Bearer tok-decoder")
        XCTAssertEqual(call.pipToken, "tok-decoder")
        XCTAssertEqual(call.contentType, "application/json")
    }

    func testEncodedBodyUsesSnakeCaseTopLevelKeysAndKeepsSchemaKeysVerbatim() async throws {
        stub { _ in DecoderLabStubResponse(rawJSON: dlWireJSON) }
        let client = makeClient()

        _ = try await client.traceDecoder(try richRequest())

        let call = try XCTUnwrap(captured.first)
        let body = try XCTUnwrap(call.body)
        for key in ["model_id", "system_prompt", "use_chat_template", "enable_thinking",
                    "max_new_tokens", "top_k_trace", "seed", "prompt", "processors"] {
            XCTAssertNotNil(body[key], "missing top-level key \(key)")
        }
        for camel in ["modelId", "systemPrompt", "useChatTemplate", "maxNewTokens", "topKTrace"] {
            XCTAssertNil(body[camel], "camelCase key \(camel) leaked onto the wire")
        }
        XCTAssertEqual(body["max_new_tokens"] as? Int, 24)
        XCTAssertEqual(body["use_chat_template"] as? Bool, true)

        let processors = try XCTUnwrap(body["processors"] as? [[String: Any]])
        XCTAssertEqual(processors.map { $0["name"] as? String },
                       ["repetition_penalty", "logit_bias", "grammar", "temperature", "top_k"])
        XCTAssertEqual(processors[0]["context_size"] as? Int, 32)
        XCTAssertNil(processors[0]["contextSize"])
        XCTAssertEqual(processors[4]["enabled"] as? Bool, false)

        // Token-id biases stay keyed by their id strings (not case-converted or re-keyed).
        let biases = try XCTUnwrap(processors[1]["biases"] as? [String: Double])
        XCTAssertEqual(biases, ["34": -100.0, "1234": 2.5])

        // The grammar's schema keeps `additionalProperties` and `is_capital` verbatim.
        let schema = try XCTUnwrap(processors[2]["json_schema"] as? [String: Any])
        XCTAssertEqual(schema["additionalProperties"] as? Bool, false)
        XCTAssertNil(schema["additional_properties"])
        XCTAssertEqual(schema["required"] as? [String], ["is_capital"])
        let properties = try XCTUnwrap(schema["properties"] as? [String: Any])
        XCTAssertNotNil(properties["is_capital"])
        XCTAssertNil(properties["isCapital"])

        let raw = String(decoding: try XCTUnwrap(call.rawBody), as: UTF8.self)
        XCTAssertTrue(raw.contains("\"additionalProperties\""))
        XCTAssertTrue(raw.contains("\"is_capital\""))
    }

    func testDecodesRealisticSnakeCaseResponse() async throws {
        stub { _ in DecoderLabStubResponse(rawJSON: dlWireJSON) }
        let client = makeClient()

        let trace = try await client.traceDecoder(try richRequest())

        XCTAssertEqual(trace.provenanceKind, .liveMLX)
        XCTAssertEqual(trace.backend, "mlx")
        XCTAssertEqual(trace.evidence, "real_model")
        XCTAssertEqual(trace.seed, 7)
        XCTAssertEqual(trace.vocabSize, 151_936)
        XCTAssertEqual(trace.eosTokenIds, [151_645])
        XCTAssertEqual(trace.generatedTokenIds, [123, 34])
        XCTAssertEqual(trace.generatedText, "{\"")
        XCTAssertEqual(trace.finishReason, "length")
        XCTAssertEqual(trace.stageOrder, ["raw_logits", "logit_bias", "grammar", "temperature"])
        XCTAssertEqual(trace.processors.map(\.name), ["logit_bias", "grammar", "temperature", "top_p"])
        XCTAssertEqual(trace.processors.last?.enabled, false)
        XCTAssertEqual(trace.timing.ttftMs, 120.25)
        XCTAssertEqual(trace.timing.decodeTokensPerS, 31.5)
        XCTAssertTrue(trace.chatTemplateApplied)

        XCTAssertEqual(trace.steps.count, 2)
        XCTAssertEqual(trace.tokenSteps.count, 2)
        let first = try XCTUnwrap(trace.steps.first)
        XCTAssertEqual(first.tokenId, 123)
        XCTAssertEqual(first.tokenText, "{")
        XCTAssertEqual(first.rawRank, 3)
        XCTAssertEqual(first.grammarMaskedCount, 151_932)
        XCTAssertEqual(first.rawTop.count, 2)
        XCTAssertEqual(first.rawTop[0].eliminatedBy, "grammar")
        XCTAssertEqual(first.rawTop[0].finalProbability, 0.0)
        XCTAssertNil(first.rawTop[0].finalLogit)
        XCTAssertNil(first.rawTop[1].eliminatedBy)
        XCTAssertEqual(first.rawTop[1].finalProbability, 0.9)
        XCTAssertEqual(first.stages.map(\.name), ["raw_logits", "grammar"])
        XCTAssertEqual(first.stage(named: "grammar")?.grammarAllowedCount, 4)
        XCTAssertEqual(first.stage(named: "grammar")?.newlyMasked, 151_932)
        // A step that omits optional lists decodes with empty defaults.
        XCTAssertEqual(trace.steps[1].stages, [])

        let grammar = try XCTUnwrap(trace.grammar)
        XCTAssertEqual(grammar.schemaSha256, "abc123")
        XCTAssertFalse(grammar.valid)
        XCTAssertEqual(grammar.errors.count, 1)
        XCTAssertEqual(grammar.maskedCounts, [151_932, nil, 151_900])

        let probe = try XCTUnwrap(trace.probe)
        XCTAssertEqual(probe.backend, "mlx")
        XCTAssertTrue(probe.rawLogits.demonstrated)
        XCTAssertTrue(probe.constrainedLogits.demonstrated)
        XCTAssertFalse(probe.kvCacheEdit.supported)
        XCTAssertEqual(probe.kvCacheEdit.reason, "no KV edits on the live path")
        XCTAssertFalse(probe.speculativeDraftVerify.supported)
        XCTAssertEqual(probe.speculativeDraftVerify.reason, "no pinned draft model")
        XCTAssertEqual(probe.kvCacheTrimmable, true)
        XCTAssertEqual(probe.cacheClasses, ["KVCache"])
    }

    func testNumpyReferenceProvenanceIsNotReportedAsLive() async throws {
        let json = dlWireJSON.replacingOccurrences(
            of: "\"provenance\": \"live_mlx\"", with: "\"provenance\": \"numpy_reference\""
        )
        stub { _ in DecoderLabStubResponse(rawJSON: json) }
        let trace = try await makeClient().traceDecoder(try richRequest())
        XCTAssertEqual(trace.provenanceKind, .numpyReference)
        XCTAssertNotEqual(trace.provenanceKind, .liveMLX)
    }

    func testUnauthorizedSurfacesTypedAPIError() async throws {
        stub { _ in
            DecoderLabStubResponse(
                statusCode: 401,
                json: ["error": ["code": "unauthorized", "message": "missing or invalid token"]]
            )
        }
        let client = makeClient()
        do {
            _ = try await client.traceDecoder(try richRequest())
            XCTFail("a 401 must not decode as a successful trace")
        } catch let error as PipChatAPIError {
            guard case .http(let status, let code, let message) = error else {
                return XCTFail("expected .http, got \(error)")
            }
            XCTAssertEqual(status, 401)
            XCTAssertEqual(code, "unauthorized")
            XCTAssertTrue(message.contains("invalid token"))
        }
    }

    func testServerErrorCodesAreSurfaced() async throws {
        stub { _ in
            DecoderLabStubResponse(
                statusCode: 400,
                json: ["error": ["code": "unsupported_grammar", "message": "unsupported grammar keyword 'pattern'"]]
            )
        }
        do {
            _ = try await makeClient().traceDecoder(try richRequest())
            XCTFail("expected an error")
        } catch let error as PipChatAPIError {
            guard case .http(let status, let code, _) = error else {
                return XCTFail("expected .http, got \(error)")
            }
            XCTAssertEqual(status, 400)
            XCTAssertEqual(code, "unsupported_grammar")
        }
    }

    func testMalformedSuccessBodyIsADecodingError() async throws {
        stub { _ in DecoderLabStubResponse(rawJSON: "{\"steps\": 5}") }
        do {
            _ = try await makeClient().traceDecoder(try richRequest())
            XCTFail("expected a decoding error")
        } catch let error as PipChatAPIError {
            guard case .decoding = error else { return XCTFail("expected .decoding, got \(error)") }
        }
    }

    func testRequestRoundTripsThroughPlainCoders() throws {
        let request = try richRequest()
        let data = try LabDecoderJSON.encoder().encode(request)
        let decoded = try LabDecoderJSON.decoder().decode(LabDecoderTraceRequest.self, from: data)
        XCTAssertEqual(decoded, request)
        let object = try dlJSONObject(data)
        XCTAssertEqual(object["prompt"] as? String, "Describe Paris.")
    }
}

/// Parses schema text with the plain decoder (the store's parser is main-actor isolated).
private enum PipDecoderLabStoreSchemaHelper {
    static func parse(_ text: String) throws -> JSONValue {
        try LabDecoderJSON.decoder().decode(JSONValue.self, from: Data(text.utf8))
    }
}

// MARK: - Store tests

@MainActor
final class PipDecoderLabLiveStoreTests: XCTestCase {
    // MARK: Offline behavior

    func testWithoutTransportProvenanceIsSampleFixtureAndRunSetsError() async {
        let store = PipDecoderLabStore()
        XCTAssertEqual(store.provenance, .sampleFixture)
        XCTAssertEqual(store.provenanceLabel, LabProvenanceKind.sampleFixture.label)
        XCTAssertFalse(store.isLiveMLX)
        XCTAssertFalse(store.isConnected)
        XCTAssertNil(store.trace)
        XCTAssertNil(store.probe)

        await store.run()

        XCTAssertNotNil(store.errorMessage)
        XCTAssertNil(store.trace)
        XCTAssertFalse(store.isRunning)
        XCTAssertEqual(store.provenance, .sampleFixture)
    }

    func testAttachAndDetachTransportResetsTraces() async {
        let transport = MockDecoderTransport()
        transport.responses = [dlResponse()]
        let store = PipDecoderLabStore(transport: transport)
        XCTAssertTrue(store.isConnected)
        await store.run()
        XCTAssertNotNil(store.trace)

        store.attachTransport(nil)

        XCTAssertFalse(store.isConnected)
        XCTAssertNil(store.trace)
        XCTAssertNil(store.previousTrace)
        XCTAssertNil(store.selectedStepIndex)
        XCTAssertEqual(store.provenance, .sampleFixture)
    }

    // MARK: Request building

    func testBuildRequestRejectsEmptyPrompt() {
        let store = PipDecoderLabStore()
        store.prompt = "   \n  "
        XCTAssertThrowsError(try store.buildRequest()) { error in
            XCTAssertEqual(error as? PipDecoderLabStore.BuildError, .emptyPrompt)
        }
    }

    func testBuildRequestRejectsInvalidSchemaOnlyWhenGrammarEnabled() throws {
        let store = PipDecoderLabStore()
        store.grammarSchemaText = "{ not json"

        // Grammar is disabled by default: a broken schema text is irrelevant.
        XCTAssertNoThrow(try store.buildRequest())

        store.setEnabled(.grammar, true)
        XCTAssertThrowsError(try store.buildRequest()) { error in
            guard case .invalidSchema? = error as? PipDecoderLabStore.BuildError else {
                return XCTFail("expected invalidSchema, got \(error)")
            }
        }

        store.grammarSchemaText = "[1, 2]"  // valid JSON but not an object
        XCTAssertThrowsError(try store.buildRequest()) { error in
            guard case .invalidSchema? = error as? PipDecoderLabStore.BuildError else {
                return XCTFail("expected invalidSchema, got \(error)")
            }
        }
    }

    func testBuildRequestIncludesGrammarSchemaOnlyWhenEnabled() throws {
        let store = PipDecoderLabStore()
        let disabled = try store.buildRequest()
        XCTAssertNil(disabled.processors.first { $0.name == .grammar }?.jsonSchema)

        store.setEnabled(.grammar, true)
        let enabled = try store.buildRequest()
        let schema = try XCTUnwrap(enabled.processors.first { $0.name == .grammar }?.jsonSchema)
        guard case .object(let fields) = schema else { return XCTFail("schema must be an object") }
        XCTAssertNotNil(fields["properties"])
        XCTAssertEqual(fields["additionalProperties"], .bool(false))

        store.setEnabled(.grammar, false)
        XCTAssertNil(try store.buildRequest().processors.first { $0.name == .grammar }?.jsonSchema)
    }

    func testBuildRequestCarriesControlsAndClampsBudgets() throws {
        let store = PipDecoderLabStore()
        store.prompt = "hello"
        store.systemPrompt = "  be terse  "
        store.modelId = "  local/model  "
        store.seed = -5
        store.maxNewTokens = 10_000
        store.useChatTemplate = false

        let request = try store.buildRequest()

        XCTAssertEqual(request.prompt, "hello")
        XCTAssertEqual(request.systemPrompt, "be terse")
        XCTAssertEqual(request.modelId, "local/model")
        XCTAssertEqual(request.seed, 0)
        XCTAssertEqual(request.maxNewTokens, 256)
        XCTAssertFalse(request.useChatTemplate)
        XCTAssertEqual(request.processors.count, LabDecoderProcessorName.allCases.count)

        store.modelId = "  "
        store.systemPrompt = ""
        store.maxNewTokens = 0
        let blank = try store.buildRequest()
        XCTAssertNil(blank.modelId)
        XCTAssertNil(blank.systemPrompt)
        XCTAssertEqual(blank.maxNewTokens, 1)
    }

    // MARK: Pipeline editing

    func testDefaultPipelineOrderAndEnabledFlags() {
        let store = PipDecoderLabStore()
        XCTAssertEqual(store.processors.map(\.name), [
            .repetitionPenalty, .frequencyPenalty, .logitBias, .grammar,
            .temperature, .topK, .topP, .minP, .typicalP,
        ])
        XCTAssertEqual(
            store.processors.filter(\.enabled).map(\.name),
            [.logitBias, .temperature, .topP, .minP]
        )
    }

    func testToggleFlipsEnabledAndKeepsParameters() {
        let store = PipDecoderLabStore()
        XCTAssertFalse(store.isEnabled(.topK))
        store.toggle(.topK)
        XCTAssertTrue(store.isEnabled(.topK))
        XCTAssertEqual(store.spec(.topK)?.k, 40)
        store.toggle(.topK)
        XCTAssertFalse(store.isEnabled(.topK))
    }

    func testMoveUpAndDownReordersAndStopsAtEdges() {
        let store = PipDecoderLabStore()
        store.move(.temperature, up: true)
        XCTAssertEqual(store.processors.map(\.name).firstIndex(of: .temperature), 3)
        XCTAssertEqual(store.processors[4].name, .grammar)

        store.move(.temperature, up: false)
        XCTAssertEqual(store.processors.map(\.name).firstIndex(of: .temperature), 4)

        let first = store.processors.first?.name
        store.move(.repetitionPenalty, up: true)  // already first: no-op
        XCTAssertEqual(store.processors.first?.name, first)

        store.move(.typicalP, up: false)  // already last: no-op
        XCTAssertEqual(store.processors.last?.name, .typicalP)
        XCTAssertEqual(Set(store.processors.map(\.name)).count, LabDecoderProcessorName.allCases.count)
    }

    func testSetValueClampsToEachProcessorsRange() {
        let store = PipDecoderLabStore()

        store.setValue(.temperature, value: 99)
        XCTAssertEqual(store.spec(.temperature)?.value, 10.0)
        store.setValue(.temperature, value: -3)
        XCTAssertEqual(store.spec(.temperature)?.value, 0.0)
        store.setValue(.temperature, value: 0.0)
        XCTAssertEqual(store.spec(.temperature)?.value, 0.0)

        store.setValue(.topP, value: 5)
        XCTAssertEqual(store.spec(.topP)?.p, 1.0)
        store.setValue(.topP, value: 0.0)
        XCTAssertEqual(store.spec(.topP)?.p, 0.01)
        store.setValue(.typicalP, value: 0.0)
        XCTAssertEqual(store.spec(.typicalP)?.p, 0.01)

        store.setValue(.minP, value: -1)
        XCTAssertEqual(store.spec(.minP)?.p, 0.0)
        store.setValue(.minP, value: 2)
        XCTAssertEqual(store.spec(.minP)?.p, 1.0)

        store.setValue(.repetitionPenalty, value: 0.2)
        XCTAssertEqual(store.spec(.repetitionPenalty)?.penalty, 1.0)
        store.setValue(.repetitionPenalty, value: 50)
        XCTAssertEqual(store.spec(.repetitionPenalty)?.penalty, 10.0)

        store.setValue(.frequencyPenalty, value: -9)
        XCTAssertEqual(store.spec(.frequencyPenalty)?.penalty, -2.0)
        store.setValue(.frequencyPenalty, value: 9)
        XCTAssertEqual(store.spec(.frequencyPenalty)?.penalty, 2.0)

        store.setValue(.topK, value: 0)
        XCTAssertEqual(store.spec(.topK)?.k, 1)
        store.setValue(.topK, value: 12.6)
        XCTAssertEqual(store.spec(.topK)?.k, 13)

        // Processors without a scalar are untouched by setValue.
        let bias = store.spec(.logitBias)
        store.setValue(.logitBias, value: 5)
        XCTAssertEqual(store.spec(.logitBias), bias)
    }

    func testSetContextSizeClampsAndAppliesOnlyToPenalties() {
        let store = PipDecoderLabStore()
        store.setContextSize(.repetitionPenalty, 100_000)
        XCTAssertEqual(store.spec(.repetitionPenalty)?.contextSize, 8192)
        store.setContextSize(.frequencyPenalty, 0)
        XCTAssertEqual(store.spec(.frequencyPenalty)?.contextSize, 1)
        store.setContextSize(.temperature, 5)
        XCTAssertNil(store.spec(.temperature)?.contextSize)
    }

    func testSetBiasEnablesClampsAndRemoveBiasDeletes() {
        let store = PipDecoderLabStore()
        store.setEnabled(.logitBias, false)

        store.setBias(tokenId: 34, bias: -100)
        XCTAssertTrue(store.isEnabled(.logitBias))
        XCTAssertEqual(store.biases, [34: -100])
        XCTAssertEqual(store.spec(.logitBias)?.biases, ["34": -100])

        store.setBias(tokenId: 7, bias: 5000)
        XCTAssertEqual(store.biases[7], 1000)
        store.setBias(tokenId: 8, bias: -5000)
        XCTAssertEqual(store.biases[8], -1000)
        store.setBias(tokenId: -1, bias: 1)  // negative ids are ignored
        XCTAssertNil(store.biases[-1])

        store.removeBias(tokenId: 34)
        XCTAssertNil(store.biases[34])
        XCTAssertEqual(Set(store.biases.keys), [7, 8])
        XCTAssertTrue(store.isEnabled(.logitBias))  // removing a bias keeps the stage on

        store.clearBiases()
        XCTAssertTrue(store.biases.isEmpty)
    }

    func testSetBiasReinsertsMissingLogitBiasStageFirst() {
        let store = PipDecoderLabStore()
        store.processors.removeAll { $0.name == .logitBias }
        store.setBias(tokenId: 3, bias: 1.5)
        XCTAssertEqual(store.processors.first?.name, .logitBias)
        XCTAssertEqual(store.biases, [3: 1.5])
    }

    func testResetPipelineRestoresDefaults() {
        let store = PipDecoderLabStore()
        store.toggle(.topK)
        store.move(.minP, up: true)
        store.setBias(tokenId: 1, bias: 2)
        store.grammarSchemaText = "{}"

        store.resetPipeline()

        XCTAssertEqual(store.processors, LabDecoderProcessorSpec.defaultPipeline())
        XCTAssertEqual(store.grammarSchemaText, PipDecoderLabStore.defaultSchemaText)
    }

    // MARK: Running

    func testRunStoresTraceSelectsFirstTokenStepAndSendsBuiltRequest() async {
        let transport = MockDecoderTransport()
        transport.responses = [dlResponse()]
        let store = PipDecoderLabStore(transport: transport)
        store.prompt = "Describe Paris."
        store.seed = 11

        await store.run()

        XCTAssertNil(store.errorMessage)
        XCTAssertFalse(store.isRunning)
        XCTAssertEqual(transport.requests.count, 1)
        XCTAssertEqual(transport.requests.first?.prompt, "Describe Paris.")
        XCTAssertEqual(transport.requests.first?.seed, 11)
        XCTAssertEqual(store.trace?.provenanceKind, .liveMLX)
        XCTAssertTrue(store.isLiveMLX)
        XCTAssertEqual(store.provenanceLabel, LabProvenanceKind.liveMLX.label)
        XCTAssertEqual(store.selectedStepIndex, 0)
        XCTAssertEqual(store.selectedStep?.tokenId, dlTokenSteps[0].id)
        XCTAssertNil(store.previousTrace)
        XCTAssertNil(store.diff)
        XCTAssertNotNil(store.probe)
        XCTAssertTrue(store.statusMessage?.contains("Live MLX") == true)
        XCTAssertTrue(store.statusMessage?.contains("4 tokens") == true)
    }

    func testSecondRunKeepsPreviousTraceAndProducesDiff() async {
        let transport = MockDecoderTransport()
        let first = dlResponse(
            processors: [
                dlEcho("temperature", params: ["value": .double(0.7)]),
                dlEcho("top_k", enabled: false, params: ["k": .int(40)]),
            ]
        )
        let second = dlResponse(
            tokens: [(123, "{"), (34, "\""), (88, "X"), (89, "Y")],
            processors: [
                dlEcho("temperature", params: ["value": .double(0.7)]),
                dlEcho("top_k", enabled: true, params: ["k": .int(40)]),
            ]
        )
        transport.responses = [first, second]
        let store = PipDecoderLabStore(transport: transport)

        await store.run()
        store.selectedStepIndex = 3
        await store.run()

        XCTAssertEqual(store.previousTrace, first)
        XCTAssertEqual(store.trace, second)
        XCTAssertEqual(store.selectedStepIndex, 0, "a new run re-selects the first token step")
        let diff = try? XCTUnwrap(store.diff)
        XCTAssertEqual(diff?.firstDivergence, 2)
        XCTAssertEqual(diff?.changedStepCount, 2)
        XCTAssertEqual(diff?.changedProcessors, ["top_k"])
        XCTAssertEqual(diff?.sameSeed, true)
        XCTAssertEqual(diff?.identical, false)
    }

    func testRunFailureSurfacesTypedErrorAndKeepsExistingTrace() async {
        let transport = MockDecoderTransport()
        transport.responses = [dlResponse()]
        let store = PipDecoderLabStore(transport: transport)
        await store.run()
        let kept = store.trace

        transport.failure = PipChatAPIError.http(status: 401, code: "unauthorized", message: "bad token")
        await store.run()

        XCTAssertEqual(store.trace, kept)
        XCTAssertTrue(store.errorMessage?.contains("401") == true)
        XCTAssertTrue(store.errorMessage?.contains("unauthorized") == true)
        XCTAssertFalse(store.isRunning)

        store.dismissMessages()
        XCTAssertNil(store.errorMessage)
        XCTAssertNil(store.statusMessage)
    }

    func testRunWithInvalidPromptNeverCallsTransport() async {
        let transport = MockDecoderTransport()
        let store = PipDecoderLabStore(transport: transport)
        store.prompt = ""

        await store.run()

        XCTAssertTrue(transport.requests.isEmpty)
        XCTAssertEqual(store.errorMessage, PipDecoderLabStore.BuildError.emptyPrompt.description)
    }

    func testRunWithGrammarEnabledSendsSchemaThroughTransport() async {
        let transport = MockDecoderTransport()
        transport.responses = [dlResponse()]
        let store = PipDecoderLabStore(transport: transport)
        store.setEnabled(.grammar, true)

        await store.run()

        let sent = transport.requests.first?.processors.first { $0.name == .grammar }
        XCTAssertEqual(sent?.enabled, true)
        XCTAssertNotNil(sent?.jsonSchema)
    }

    func testSelectedStepIsNilWhenIndexMissing() async {
        let transport = MockDecoderTransport()
        transport.responses = [dlResponse()]
        let store = PipDecoderLabStore(transport: transport)
        await store.run()
        store.selectedStepIndex = 99
        XCTAssertNil(store.selectedStep)
        store.selectedStepIndex = 2
        XCTAssertEqual(store.selectedStep?.tokenId, dlTokenSteps[2].id)
    }
}

// MARK: - Protocol gate panel (live probe)

final class PipDecoderLabLiveProtocolGateTests: XCTestCase {
    func testLiveGatesDisableSpeculativeWithProbeReasonAndEnableCFGConstrained() throws {
        let probe = dlProbe(constrainedDemonstrated: true)
        let model = ProtocolGatePanelModel(liveProbe: probe, provenanceLabel: "Live MLX")

        XCTAssertEqual(model.provenanceLabel, "Live MLX")
        XCTAssertEqual(model.liveProbe, probe)
        XCTAssertTrue(model.capabilitiesProven)

        let speculative = try XCTUnwrap(model.gates.first { $0.protocolID == .speculativeDraftVerify })
        XCTAssertFalse(speculative.enabled)
        XCTAssertEqual(speculative.reasons.first, probe.speculativeDraftVerify.reason)
        XCTAssertEqual(speculative.backendID, "mlx")

        let cfg = try XCTUnwrap(model.gates.first { $0.protocolID == .cfgConstrained })
        XCTAssertTrue(cfg.enabled)
        XCTAssertTrue(cfg.reasons.joined().contains("constrained_logits demonstrated"))
        XCTAssertEqual(cfg.backendID, "mlx")

        // Paired-pass and secondary-model protocols are honestly off on a single live checkpoint.
        for id in [DecoderProtocolID.classifierFreeGuidance, .contrastiveDecoding] {
            let gate = try XCTUnwrap(model.gates.first { $0.protocolID == id })
            XCTAssertFalse(gate.enabled, "\(id) must stay disabled on the live path")
            XCTAssertFalse(gate.reasons.isEmpty)
        }
    }

    func testCFGConstrainedAsksForGrammarStageUntilDemonstrated() throws {
        let model = ProtocolGatePanelModel(
            liveProbe: dlProbe(constrainedDemonstrated: false), provenanceLabel: "Live MLX"
        )
        let cfg = try XCTUnwrap(model.gates.first { $0.protocolID == .cfgConstrained })
        XCTAssertTrue(cfg.enabled, "supported capability keeps the gate open")
        XCTAssertTrue(cfg.reasons.joined().contains("enable the JSON grammar stage"))
    }

    func testCFGConstrainedDisabledWhenBackendCannotConstrain() throws {
        let unsupported = LabDecoderProbe(
            backend: "ollama",
            rawLogits: LabDecoderCapabilityFlag(supported: true, demonstrated: false),
            constrainedLogits: LabDecoderCapabilityFlag(
                supported: false, reason: "black-box backend exposes no logits"
            ),
            tokenLogprobs: LabDecoderCapabilityFlag(supported: false),
            kvCacheEdit: LabDecoderCapabilityFlag(supported: false, reason: "n/a"),
            speculativeDraftVerify: LabDecoderCapabilityFlag(supported: false, reason: "n/a")
        )
        let model = ProtocolGatePanelModel(liveProbe: unsupported, provenanceLabel: "Live Ollama")
        let cfg = try XCTUnwrap(model.gates.first { $0.protocolID == .cfgConstrained })
        XCTAssertFalse(cfg.enabled)
        XCTAssertTrue(cfg.reasons.joined().contains("black-box backend exposes no logits"))
        XCTAssertFalse(model.capabilitiesProven)
    }

    func testSampleModelHasNoLiveProbe() {
        let model = ProtocolGatePanelModel()
        XCTAssertNil(model.liveProbe)
        XCTAssertEqual(model.provenanceLabel, "Sample Fixture")
    }
}

// MARK: - Same-seed diff

final class PipDecoderLabLiveDiffTests: XCTestCase {
    func testIdenticalTracesHaveNoDivergence() {
        let a = dlResponse()
        let b = dlResponse()
        let diff = LabDecoderTraceDiff.compare(previous: a, current: b)
        XCTAssertTrue(diff.identical)
        XCTAssertNil(diff.firstDivergence)
        XCTAssertEqual(diff.changedStepCount, 0)
        XCTAssertEqual(diff.previousTokenCount, 4)
        XCTAssertEqual(diff.currentTokenCount, 4)
        XCTAssertTrue(diff.sameSeed)
        XCTAssertTrue(diff.sameModel)
        XCTAssertTrue(diff.changedProcessors.isEmpty)
    }

    func testDivergingTracesReportFirstDivergenceAndChangedStepCount() {
        let a = dlResponse(tokens: [(1, "a"), (2, "b"), (3, "c"), (4, "d")])
        let b = dlResponse(tokens: [(1, "a"), (2, "b"), (9, "z"), (4, "d")])
        let diff = LabDecoderTraceDiff.compare(previous: a, current: b)
        XCTAssertFalse(diff.identical)
        XCTAssertEqual(diff.firstDivergence, 2)
        XCTAssertEqual(diff.changedStepCount, 1)
    }

    func testLengthMismatchCountsTheTail() {
        let a = dlResponse(tokens: [(1, "a"), (2, "b")])
        let b = dlResponse(tokens: [(1, "a"), (2, "b"), (3, "c"), (4, "d")])
        let diff = LabDecoderTraceDiff.compare(previous: a, current: b)
        XCTAssertEqual(diff.firstDivergence, 2)
        XCTAssertEqual(diff.changedStepCount, 2)
        XCTAssertEqual(diff.previousTokenCount, 2)
        XCTAssertEqual(diff.currentTokenCount, 4)
    }

    func testChangedProcessorNamesSeedAndModelFlags() {
        let a = dlResponse(
            seed: 1,
            modelId: "model-a",
            processors: [
                dlEcho("temperature", params: ["value": .double(0.7)]),
                dlEcho("top_p", params: ["p": .double(0.95)]),
                dlEcho("min_p", enabled: false, params: ["p": .double(0.05)]),
            ]
        )
        let b = dlResponse(
            seed: 2,
            modelId: "model-b",
            processors: [
                dlEcho("temperature", params: ["value": .double(1.2)]),
                dlEcho("top_p", params: ["p": .double(0.95)]),
                dlEcho("min_p", enabled: true, params: ["p": .double(0.05)]),
            ]
        )
        let diff = LabDecoderTraceDiff.compare(previous: a, current: b)
        XCTAssertEqual(diff.changedProcessors, ["min_p", "temperature"])
        XCTAssertFalse(diff.sameSeed)
        XCTAssertFalse(diff.sameModel)
    }

    func testReorderingIsReportedAsOrderChange() {
        let temperature = dlEcho("temperature", params: ["value": .double(0.7)])
        let topP = dlEcho("top_p", params: ["p": .double(0.95)])
        let diff = LabDecoderTraceDiff.compare(
            previous: dlResponse(processors: [temperature, topP]),
            current: dlResponse(processors: [topP, temperature])
        )
        XCTAssertEqual(diff.changedProcessors, ["order"])
    }

    func testFailedStepsWithoutTokensAreIgnored() {
        let failed = LabDecoderStep(index: 2, position: 12, tokenId: nil, tokenText: nil, failureReason: "grammar_dead_end")
        var withFailure = dlResponse(tokens: [(1, "a"), (2, "b")])
        withFailure = LabDecoderTraceResponse(
            provenance: withFailure.provenance,
            backend: withFailure.backend,
            evidence: withFailure.evidence,
            modelId: withFailure.modelId,
            seed: withFailure.seed,
            maxNewTokens: withFailure.maxNewTokens,
            processors: withFailure.processors,
            steps: withFailure.steps + [failed]
        )
        XCTAssertEqual(withFailure.tokenSteps.count, 2)
        let diff = LabDecoderTraceDiff.compare(
            previous: dlResponse(tokens: [(1, "a"), (2, "b")]), current: withFailure
        )
        XCTAssertTrue(diff.identical)
    }
}
