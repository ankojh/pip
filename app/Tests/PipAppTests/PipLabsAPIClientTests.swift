// Pip v2 · P0·2 Loopback Labs API client, SSE & preset tests.
//
// Uses an isolated `URLProtocol` stub on `URLSessionConfiguration.ephemeral`
// so every test runs deterministically with zero Python processes, sockets,
// or GPU dependencies.

import Foundation
import PipSchema
import PipShell
import XCTest

final class PipLabsAPIClientTests: XCTestCase {
    // MARK: - Isolated URLProtocol stub

    private struct StubResponse {
        let statusCode: Int
        let headers: [String: String]
        let chunks: [Data]

        init(
            statusCode: Int = 200,
            headers: [String: String] = ["Content-Type": "application/json"],
            body: Data
        ) {
            self.statusCode = statusCode
            self.headers = headers
            self.chunks = [body]
        }

        init(
            statusCode: Int = 200,
            headers: [String: String] = ["Content-Type": "text/event-stream"],
            chunks: [Data]
        ) {
            self.statusCode = statusCode
            self.headers = headers
            self.chunks = chunks
        }
    }

    private final class LabsStubURLProtocol: URLProtocol {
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
                for chunk in stub.chunks where !chunk.isEmpty {
                    client?.urlProtocol(self, didLoad: chunk)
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
        config.protocolClasses = [LabsStubURLProtocol.self]
        return URLSession(configuration: config)
    }

    private func setHandler(_ handler: @escaping (URLRequest, Data?) throws -> StubResponse) {
        LabsStubURLProtocol.lock.lock()
        LabsStubURLProtocol.handler = handler
        LabsStubURLProtocol.lock.unlock()
    }

    override func tearDown() {
        LabsStubURLProtocol.lock.lock()
        LabsStubURLProtocol.handler = nil
        LabsStubURLProtocol.lock.unlock()
        super.tearDown()
    }

    // MARK: - ChatProviderPreset.mlxLocal & validation

    func testMlxLocalPresetPropertiesAndRoundTrip() throws {
        XCTAssertEqual(ChatProviderPreset.mlxLocal.rawValue, "mlx_local")
        XCTAssertEqual(ChatProviderPreset.mlxLocal.title, "Local MLX")
        XCTAssertEqual(ChatProviderPreset.mlxLocal.defaultBaseURL, "mlx://local")
        XCTAssertTrue(ChatProviderPreset.mlxLocal.isLocalMLX)
        XCTAssertFalse(ChatProviderPreset.mlxLocal.requiresBaseURL)
        XCTAssertFalse(ChatProviderPreset.mlxLocal.isRemote)

        let config = ChatRuntimeConfig(
            providerPreset: .mlxLocal,
            baseUrl: "",
            allowRemote: false,
            defaultModel: "mlx-community/Qwen2.5-7B-Instruct-4bit",
            adapterPath: "/tmp/adapters/lora_v1",
            adapterScale: 0.75
        )
        XCTAssertEqual(config.resolvedBaseURL, "mlx://local")

        let encoded = try ChatJSON.encoder().encode(config)
        let decoded = try ChatJSON.decoder().decode(ChatRuntimeConfig.self, from: encoded)
        XCTAssertEqual(decoded.providerPreset, .mlxLocal)
        XCTAssertEqual(decoded.defaultModel, "mlx-community/Qwen2.5-7B-Instruct-4bit")
        XCTAssertEqual(decoded.adapterPath, "/tmp/adapters/lora_v1")
        XCTAssertEqual(decoded.adapterScale, 0.75, accuracy: 0.0001)
    }

    func testSettingsValidationAllowsMlxLocalWithoutHTTPBaseURL() {
        let emptyURL = ChatRuntimeConfig(
            providerPreset: .mlxLocal,
            baseUrl: "",
            allowRemote: false,
            defaultModel: "mlx-community/Llama-3.2-3B-Instruct-4bit"
        )
        XCTAssertTrue(ChatSettingsValidation.validate(emptyURL).isValid)

        let canonicalURL = ChatRuntimeConfig(
            providerPreset: .mlxLocal,
            baseUrl: "mlx://local",
            allowRemote: false,
            defaultModel: "mlx-community/Llama-3.2-3B-Instruct-4bit"
        )
        XCTAssertTrue(ChatSettingsValidation.validate(canonicalURL).isValid)

        let badRemote = ChatRuntimeConfig(
            providerPreset: .mlxLocal,
            baseUrl: "http://127.0.0.1:11434/v1",
            allowRemote: true,
            defaultModel: ""
        )
        let problems = ChatSettingsValidation.validate(badRemote).problems
        XCTAssertEqual(problems.count, 2)
        XCTAssertTrue(problems.contains { $0.contains("mlx://local") })
        XCTAssertTrue(problems.contains { $0.contains("remote") })
    }

    // MARK: - Shared endpoint config & bearer auth

    func testLabsClientSharesEndpointConfigWithChatClient() {
        let session = makeSession()
        let chatClient = PipChatHTTPClient(
            baseURL: URL(string: "http://127.0.0.1:49200")!,
            token: "shared-secret-token",
            session: session
        )
        let labsClient = PipLabsAPIClient(sharing: chatClient, session: session)
        XCTAssertEqual(labsClient.endpointConfig, chatClient.endpointConfig)
        XCTAssertEqual(labsClient.endpointConfig.token, "shared-secret-token")
    }

    func testCapabilitiesRequestInjectsBearerHeaderAndDecodesLiveMLX() async throws {
        var capturedAuth: String?
        var capturedLegacyToken: String?
        var capturedPath: String?
        setHandler { req, _ in
            capturedAuth = req.value(forHTTPHeaderField: "Authorization")
            capturedLegacyToken = req.value(forHTTPHeaderField: "X-Pip-Token")
            capturedPath = req.url?.path
            let json = #"""
            {
              "active_provider": "mlx_local",
              "provider_kind": "mlx_local",
              "active_model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
              "loaded_mlx_model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
              "mlx_installed": true,
              "mlx_worker_alive": true,
              "whitebox_supported": true,
              "lora_supported": true,
              "dpo_supported": true,
              "grpo_supported": true,
              "provenance": "live_mlx",
              "local_mlx_models": [
                {
                  "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                  "path": "/Users/dev/.cache/huggingface/hub/models--mlx-community--Qwen2.5-7B-Instruct-4bit/snapshots/abc",
                  "source": "hf_cache",
                  "size_bytes": 4500000000,
                  "model_type": "qwen2",
                  "quantization_bits": 4,
                  "has_chat_template": true,
                  "adapters": ["lora_v1"]
                }
              ],
              "unavailable_reasons": {}
            }
            """#
            return StubResponse(body: Data(json.utf8))
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "labs-bearer-42",
            session: makeSession()
        )
        let caps = try await client.fetchCapabilities()

        XCTAssertEqual(capturedPath, "/v1/labs/capabilities")
        XCTAssertEqual(capturedAuth, "Bearer labs-bearer-42")
        XCTAssertEqual(capturedLegacyToken, "labs-bearer-42")
        XCTAssertEqual(caps.activeProvider, "mlx_local")
        XCTAssertEqual(caps.provenance, .liveMLX)
        XCTAssertTrue(caps.mlxInstalled)
        XCTAssertTrue(caps.whiteboxSupported)
        XCTAssertTrue(caps.loraSupported)
        XCTAssertTrue(caps.dpoSupported)
        XCTAssertTrue(caps.grpoSupported)
        XCTAssertEqual(caps.localMlxModels.count, 1)
        XCTAssertEqual(caps.localMlxModels[0].quantizationBits, 4)
        XCTAssertEqual(caps.localMlxModels[0].adapters, ["lora_v1"])
        XCTAssertNil(caps.primaryUnavailableReason)
    }

    func testCapabilitiesDecodesBlackBoxUnavailableReasons() async throws {
        setHandler { _, _ in
            let json = #"""
            {
              "active_provider": "local_ollama",
              "provider_kind": "ollama",
              "active_model": "gemma4:12b",
              "loaded_mlx_model": null,
              "mlx_installed": true,
              "mlx_worker_alive": false,
              "whitebox_supported": false,
              "lora_supported": false,
              "dpo_supported": false,
              "grpo_supported": false,
              "provenance": "live_ollama",
              "local_mlx_models": [],
              "unavailable_reasons": {
                "whitebox": "Active provider 'local_ollama' is a black-box HTTP endpoint. Switch to Local MLX.",
                "lora": "Active provider 'local_ollama' is a black-box HTTP endpoint. Switch to Local MLX."
              }
            }
            """#
            return StubResponse(body: Data(json.utf8))
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "tok",
            session: makeSession()
        )
        let caps = try await client.fetchCapabilities()

        XCTAssertEqual(caps.provenance, .liveOllama)
        XCTAssertFalse(caps.whiteboxSupported)
        XCTAssertFalse(caps.loraSupported)
        XCTAssertEqual(
            caps.primaryUnavailableReason,
            "Active provider 'local_ollama' is a black-box HTTP endpoint. Switch to Local MLX."
        )
    }

    func testUnauthorized401IsSurfacedAsTypedAPIError() async {
        setHandler { _, _ in
            let body = Data(#"{"error":{"code":"unauthorized","message":"missing or invalid daemon token"}}"#.utf8)
            return StubResponse(statusCode: 401, body: body)
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "wrong-token",
            session: makeSession()
        )

        do {
            _ = try await client.fetchMemory()
            XCTFail("Expected 401 error")
        } catch let error as PipChatAPIError {
            XCTAssertEqual(
                error,
                .http(
                    status: 401,
                    code: "unauthorized",
                    message: "missing or invalid daemon token"
                )
            )
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }
    }

    // MARK: - Memory endpoint

    func testFetchMemoryDecodes48GBBudgetEnvelopeAndFormatting() async throws {
        setHandler { req, _ in
            XCTAssertEqual(req.url?.path, "/v1/labs/memory")
            XCTAssertEqual(req.value(forHTTPHeaderField: "Authorization"), "Bearer mem-tok")
            let json = #"""
            {
              "profile_id": "apple_silicon_48gb",
              "total_unified_bytes": 51539607552,
              "os_and_ui_reserve_bytes": 8589934592,
              "stop_path_reserve_bytes": 268435456,
              "safety_margin_bytes": 2576980378,
              "available_for_model_bytes": 40104257126,
              "ollama_loaded_bytes": 4294967296,
              "ollama_models": [
                {
                  "name": "gemma4:12b",
                  "size_bytes": 8589934592,
                  "size_vram_bytes": 4294967296,
                  "resident_bytes": 4294967296,
                  "expires_at": "2026-12-16T08:00:00Z"
                }
              ],
              "mlx_active_bytes": 6442450944,
              "mlx_peak_bytes": 8589934592,
              "mlx_cache_bytes": 536870912,
              "mlx_loaded_model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
              "leased_bytes": 6442450944,
              "committed_bytes": 10737418240,
              "headroom_bytes": 29366838886,
              "usage_fraction": 0.2677,
              "active_leases": [
                {
                  "lease_id": "lease_1",
                  "owner": "mlx_worker",
                  "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                  "estimated_bytes": 6442450944,
                  "evicted_ollama_models": []
                }
              ]
            }
            """#
            return StubResponse(body: Data(json.utf8))
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "mem-tok",
            session: makeSession()
        )
        let mem = try await client.fetchMemory()

        XCTAssertEqual(mem.profileId, "apple_silicon_48gb")
        XCTAssertEqual(mem.totalGiB, 48.0, accuracy: 0.01)
        XCTAssertEqual(mem.committedGiB, 10.0, accuracy: 0.01)
        XCTAssertEqual(mem.mlxActiveGiB, 6.0, accuracy: 0.01)
        XCTAssertEqual(mem.mlxPeakGiB, 8.0, accuracy: 0.01)
        XCTAssertEqual(mem.ollamaLoadedGiB, 4.0, accuracy: 0.01)
        XCTAssertEqual(mem.ollamaModels.count, 1)
        XCTAssertEqual(mem.activeLeases.count, 1)
        XCTAssertEqual(mem.clampedUsageFraction, 0.2677, accuracy: 0.0001)
        XCTAssertTrue(mem.compactLabel.contains("10.0 / 37.3 GB") || mem.compactLabel.contains("10.0 / 37.4 GB"))
        XCTAssertTrue(mem.detailedTooltip.contains("Qwen2.5-7B-Instruct-4bit"))
        XCTAssertTrue(mem.detailedTooltip.contains("Ollama: 4.00 GB"))
    }

    // MARK: - Jobs list & cancel

    func testListJobsAndCancelJob() async throws {
        var capturedMethod: String?
        var capturedQuery: String?
        var capturedCancelBody: Data?

        setHandler { req, body in
            capturedMethod = req.httpMethod
            capturedQuery = req.url?.query
            if req.url?.path == "/v1/labs/jobs" {
                let json = #"""
                {
                  "jobs": [
                    {
                      "id": "job_lora_1",
                      "kind": "lora_train",
                      "title": "LoRA rank 8",
                      "status": "running",
                      "progress": 0.4,
                      "created_at_ms": 1000,
                      "started_at_ms": 1010,
                      "finished_at_ms": null,
                      "updated_at_ms": 1500,
                      "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                      "provenance": "live_mlx",
                      "metadata": {"rank": 8},
                      "result": null,
                      "error": null,
                      "event_count": 3
                    }
                  ]
                }
                """#
                return StubResponse(body: Data(json.utf8))
            }
            capturedCancelBody = body
            let json = #"""
            {
              "job": {
                "id": "job_lora_1",
                "kind": "lora_train",
                "title": "LoRA rank 8",
                "status": "cancelled",
                "progress": 0.4,
                "created_at_ms": 1000,
                "started_at_ms": 1010,
                "finished_at_ms": 1800,
                "updated_at_ms": 1800,
                "model_id": "mlx-community/Qwen2.5-7B-Instruct-4bit",
                "provenance": "live_mlx",
                "metadata": {"rank": 8},
                "result": null,
                "error": "user_clicked_stop",
                "event_count": 4
              },
              "status": "cancelled"
            }
            """#
            return StubResponse(body: Data(json.utf8))
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "job-tok",
            session: makeSession()
        )

        let jobs = try await client.listJobs(status: .running, kind: "lora_train")
        XCTAssertEqual(capturedMethod, "GET")
        XCTAssertEqual(capturedQuery, "status=running&kind=lora_train")
        XCTAssertEqual(jobs.count, 1)
        XCTAssertEqual(jobs[0].id, "job_lora_1")
        XCTAssertEqual(jobs[0].status, .running)
        XCTAssertFalse(jobs[0].status.isTerminal)
        XCTAssertEqual(jobs[0].metadata["rank"], .int(8))

        let cancelled = try await client.cancelJob(id: "job_lora_1", reason: "user_clicked_stop")
        XCTAssertEqual(capturedMethod, "POST")
        XCTAssertEqual(cancelled.status, .cancelled)
        XCTAssertTrue(cancelled.status.isTerminal)
        XCTAssertEqual(cancelled.error, "user_clicked_stop")
        let bodyJSON = try JSONSerialization.jsonObject(with: XCTUnwrap(capturedCancelBody)) as? [String: Any]
        XCTAssertEqual(bodyJSON?["reason"] as? String, "user_clicked_stop")
    }

    // MARK: - SSE job event stream

    func testStreamJobEventsParsesChunkedSSEAndSendsLastEventID() async throws {
        var capturedAccept: String?
        var capturedLastEventID: String?
        var capturedAuth: String?
        var capturedURL: URL?

        let frame1 = "id: 2\nevent: step\ndata: {\"seq\":2,\"job_id\":\"job_9\",\"event\":\"step\",\"timestamp_ms\":2000,\"data\":{\"step\":1,\"loss\":1.42}}\n\n"
        let frame2 = "id: 3\nevent: status\ndata: {\"seq\":3,\"job_id\":\"job_9\",\"event\":\"status\",\"timestamp_ms\":2100,\"data\":{\"status\":\"completed\",\"progress\":1.0}}\n\n"
        let combined = frame1 + frame2
        // Split across mid-frame boundaries to verify incremental parsing.
        let rawBytes = Array(combined.utf8)
        let splitIndex = rawBytes.count / 2
        let chunkA = Data(rawBytes[..<splitIndex])
        let chunkB = Data(rawBytes[splitIndex...])

        setHandler { req, _ in
            capturedAccept = req.value(forHTTPHeaderField: "Accept")
            capturedLastEventID = req.value(forHTTPHeaderField: "Last-Event-ID")
            capturedAuth = req.value(forHTTPHeaderField: "Authorization")
            capturedURL = req.url
            return StubResponse(
                statusCode: 200,
                headers: ["Content-Type": "text/event-stream"],
                chunks: [chunkA, chunkB]
            )
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "sse-tok",
            session: makeSession()
        )

        var received: [LabJobEvent] = []
        for try await event in client.streamJobEvents(jobId: "job_9", afterSeq: 1) {
            received.append(event)
        }

        XCTAssertEqual(capturedAccept, "text/event-stream")
        XCTAssertEqual(capturedLastEventID, "1")
        XCTAssertEqual(capturedAuth, "Bearer sse-tok")
        XCTAssertEqual(capturedURL?.path, "/v1/labs/jobs/job_9/events")
        XCTAssertEqual(capturedURL?.query, "after_seq=1")
        XCTAssertEqual(received.count, 2)
        guard received.count == 2 else { return }
        XCTAssertEqual(received[0].seq, 2)
        XCTAssertEqual(received[0].event, "step")
        XCTAssertEqual(received[0].data["loss"], .double(1.42))
        XCTAssertEqual(received[1].seq, 3)
        XCTAssertEqual(received[1].event, "status")
        XCTAssertEqual(received[1].data["status"], .string("completed"))
    }

    func testStreamJobEventsSurfaces401Unauthorized() async {
        setHandler { _, _ in
            let body = Data(#"{"error":{"code":"unauthorized","message":"missing or invalid daemon token"}}"#.utf8)
            return StubResponse(statusCode: 401, body: body)
        }

        let client = PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "bad-tok",
            session: makeSession()
        )

        do {
            for try await _ in client.streamJobEvents(jobId: "job_9") {
                XCTFail("Should not yield events on 401")
            }
            XCTFail("Expected 401 error from SSE stream")
        } catch let error as PipChatAPIError {
            XCTAssertEqual(
                error,
                .http(
                    status: 401,
                    code: "unauthorized",
                    message: "missing or invalid daemon token"
                )
            )
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    // MARK: - /v1/models?preset=mlx_local discovery on PipChatHTTPClient

    func testChatClientDiscoversLocalMLXModelsViaPresetQuery() async throws {
        var capturedPath: String?
        var capturedQuery: String?

        setHandler { req, _ in
            capturedPath = req.url?.path
            capturedQuery = req.url?.query
            let json = #"""
            {
              "models": ["mlx-community/Qwen2.5-7B-Instruct-4bit"],
              "preset": "mlx_local",
              "base_url": "mlx://local",
              "model": "mlx-community/Qwen2.5-7B-Instruct-4bit"
            }
            """#
            return StubResponse(body: Data(json.utf8))
        }

        let chatClient = PipChatHTTPClient(
            baseURL: URL(string: "http://127.0.0.1:49201")!,
            token: "chat-tok",
            session: makeSession()
        )
        let response = try await chatClient.listModels(preset: .mlxLocal, baseURL: nil)
        XCTAssertEqual(capturedPath, "/v1/models")
        XCTAssertEqual(capturedQuery, "preset=mlx_local")
        XCTAssertEqual(response.preset, "mlx_local")
        XCTAssertEqual(response.models, ["mlx-community/Qwen2.5-7B-Instruct-4bit"])
    }

    // MARK: - Provenance & memory header telemetry

    func testHeaderTelemetryDistinguishesAllFourProvenanceStatesAndOfflineFallback() {
        let liveMLX = LabCapabilities(
            activeProvider: "mlx_local",
            providerKind: "mlx_local",
            activeModel: "Qwen2.5-7B-4bit",
            loadedMlxModel: "Qwen2.5-7B-4bit",
            mlxInstalled: true,
            mlxWorkerAlive: true,
            whiteboxSupported: true,
            loraSupported: true,
            dpoSupported: true,
            grpoSupported: true,
            provenance: .liveMLX
        )
        let highMem = LabMemoryStatus(
            committedBytes: 36 * 1_073_741_824,
            usageFraction: 0.92
        )
        let mlxTelemetry = PipLabsHeaderTelemetry.resolve(capabilities: liveMLX, memory: highMem)
        XCTAssertEqual(mlxTelemetry.provenance, .liveMLX)
        XCTAssertEqual(mlxTelemetry.provenanceLabel, "Live MLX")
        XCTAssertTrue(mlxTelemetry.capabilitySummary.contains("White-box"))
        XCTAssertTrue(mlxTelemetry.capabilitySummary.contains("LoRA"))
        XCTAssertTrue(mlxTelemetry.isMemoryHigh)
        XCTAssertEqual(mlxTelemetry.memoryFraction ?? -1, 0.92, accuracy: 0.001)

        let liveOllama = LabCapabilities(
            activeProvider: "local_ollama",
            providerKind: "ollama",
            activeModel: "gemma4",
            mlxInstalled: false,
            whiteboxSupported: false,
            loraSupported: false,
            provenance: .liveOllama,
            unavailableReasons: ["whitebox": "Black-box HTTP provider"]
        )
        let ollamaTelemetry = PipLabsHeaderTelemetry.resolve(capabilities: liveOllama, memory: nil)
        XCTAssertEqual(ollamaTelemetry.provenance, .liveOllama)
        XCTAssertEqual(ollamaTelemetry.provenanceLabel, "Live Ollama")
        XCTAssertEqual(ollamaTelemetry.capabilitySummary, "Black-box")
        XCTAssertTrue(ollamaTelemetry.capabilityDetail.contains("Black-box HTTP provider"))
        XCTAssertEqual(ollamaTelemetry.memoryLabel, "Memory —")
        XCTAssertNil(ollamaTelemetry.memoryFraction)

        let numpyTelemetry = PipLabsHeaderTelemetry.resolve(
            capabilities: nil,
            memory: nil,
            fallbackProvenance: .numpyReference
        )
        XCTAssertEqual(numpyTelemetry.provenance, .numpyReference)
        XCTAssertEqual(numpyTelemetry.provenanceLabel, "NumPy Reference")
        XCTAssertEqual(numpyTelemetry.capabilitySummary, "CPU Reference")

        let fixtureTelemetry = PipLabsHeaderTelemetry.resolve(
            capabilities: nil,
            memory: nil,
            fallbackProvenance: .sampleFixture
        )
        XCTAssertEqual(fixtureTelemetry.provenance, .sampleFixture)
        XCTAssertEqual(fixtureTelemetry.provenanceLabel, "Sample Fixture")
        XCTAssertFalse(fixtureTelemetry.isLiveDaemon)
    }
}
