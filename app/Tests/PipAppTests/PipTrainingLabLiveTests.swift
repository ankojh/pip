// Pip v2 · P2·2 Training Lab & LoRA hot-swap tests.
//
// Fully offline: a private `URLProtocol` stub drives the loopback client, and a
// hand-written `PipLabsTransport` mock drives the Training / Adapter / Chat
// stores. No network, daemon, Python or Keychain is touched.

import Foundation
import PipSchema
import XCTest

@testable import PipShell

// MARK: - Isolated URLProtocol stub

private struct TrainingLabStubResponse {
    let statusCode: Int
    let headers: [String: String]
    let chunks: [Data]

    init(statusCode: Int = 200, json: Any) {
        self.statusCode = statusCode
        self.headers = ["Content-Type": "application/json"]
        self.chunks = [(try? JSONSerialization.data(withJSONObject: json)) ?? Data()]
    }

    init(statusCode: Int = 200, sse: String) {
        self.statusCode = statusCode
        self.headers = ["Content-Type": "text/event-stream"]
        self.chunks = [Data(sse.utf8)]
    }
}

private final class TrainingLabStubURLProtocol: URLProtocol {
    static let lock = NSLock()
    static var handler: ((URLRequest, Data?) throws -> TrainingLabStubResponse)?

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

private func tlEncode<T: Encodable>(_ value: T) -> Any {
    let data = (try? ChatJSON.encoder().encode(value)) ?? Data("{}".utf8)
    return (try? JSONSerialization.jsonObject(with: data)) ?? [:]
}

private func tlDataset(_ id: String, name: String? = nil) -> LabSftDataset {
    LabSftDataset(
        datasetId: id,
        name: name ?? id,
        trainCount: 8,
        validCount: 2,
        totalCount: 10,
        redactionCount: 1
    )
}

private func tlAdapter(
    _ id: String,
    name: String? = nil,
    active: Bool = false,
    scale: Double? = nil
) -> LabLoraAdapter {
    LabLoraAdapter(
        adapterId: id,
        name: name ?? id,
        baseModel: "mlx-community/test-4bit",
        hyperparameters: ["lora_rank": .int(8), "lora_alpha": .double(16.0)],
        adapterPath: "/adapters/\(id)",
        isActive: active,
        activeScale: scale
    )
}

private func tlJob(_ id: String, _ status: LabJobStatus) -> LabJobRecord {
    LabJobRecord(id: id, kind: "lora_training", title: "LoRA", status: status)
}

private func tlEvent(
    _ seq: Int,
    _ name: String,
    job: String = "job-1",
    _ data: [String: JSONValue] = [:]
) -> LabJobEvent {
    LabJobEvent(seq: seq, jobId: job, event: name, timestampMs: seq * 10, data: data)
}

private func tlStep(_ seq: Int, step: Int, loss: Double) -> LabJobEvent {
    tlEvent(seq, "step", [
        "step": .int(step),
        "total_steps": .int(4),
        "train_loss": .double(loss),
        "val_loss": .double(loss + 0.5),
        "grad_norm": .double(1.25),
        "tokens_per_sec": .double(321.0),
        "peak_memory_gb": .double(Double(step)),
        "active_memory_gb": .double(2.0),
        "eta_seconds": .double(10.0),
        "progress": .double(Double(step) / 4.0),
    ])
}

// MARK: - Mock transport

private final class MockTrainingLabsTransport: PipLabsTransport {
    var caps = LabCapabilities(
        activeProvider: ChatProviderPreset.mlxLocal.rawValue,
        providerKind: "mlx",
        activeModel: "mlx-community/test-4bit",
        mlxInstalled: true,
        whiteboxSupported: true,
        loraSupported: true,
        provenance: .liveMLX
    )
    var datasets: [LabSftDataset] = [tlDataset("ds-1")]
    var adapterList = LabAdapterListResponse()
    var failActivate: Error?
    var failDelete: Error?
    var failPause: Error?

    // Recorded calls
    var exportRequests: [LabExportThreadsRequest] = []
    var importRequests: [LabImportDatasetRequest] = []
    var trainRequests: [LabLoraTrainingRequest] = []
    var pauses: [(id: String, reason: String?)] = []
    var resumes: [String] = []
    var cancels: [String] = []
    var streamCalls: [(jobId: String, afterSeq: Int)] = []
    var activations: [(id: String, scale: Double)] = []
    var detachCount = 0
    var fuses: [(id: String, scale: Double?, name: String?, dequantize: Bool)] = []
    var deletes: [String] = []

    /// One scripted event list per `streamJobEvents` call (consumed in order).
    var scriptedStreams: [[LabJobEvent]] = []
    var jobId = "job-1"

    func fetchCapabilities() async throws -> LabCapabilities { caps }
    func fetchMemory() async throws -> LabMemoryStatus { LabMemoryStatus() }
    func listJobs(status: LabJobStatus?, kind: String?) async throws -> [LabJobRecord] { [] }

    func cancelJob(id: String, reason: String?) async throws -> LabJobRecord {
        cancels.append(id)
        return tlJob(id, .cancelled)
    }

    func streamJobEvents(jobId: String, afterSeq: Int) -> AsyncThrowingStream<LabJobEvent, Error> {
        streamCalls.append((jobId, afterSeq))
        let events = scriptedStreams.isEmpty ? [] : scriptedStreams.removeFirst()
        return AsyncThrowingStream { continuation in
            for event in events { continuation.yield(event) }
            continuation.finish()
        }
    }

    func pauseJob(id: String, reason: String?) async throws -> LabJobRecord {
        if let failPause { throw failPause }
        pauses.append((id, reason))
        return tlJob(id, .paused)
    }

    func resumeJob(id: String) async throws -> LabJobRecord {
        resumes.append(id)
        return tlJob(id, .running)
    }

    func listDatasets() async throws -> [LabSftDataset] { datasets }

    func exportThreadsToDataset(_ request: LabExportThreadsRequest) async throws -> LabSftDataset {
        exportRequests.append(request)
        return tlDataset("ds-exported", name: request.name)
    }

    func importDataset(_ request: LabImportDatasetRequest) async throws -> LabSftDataset {
        importRequests.append(request)
        return tlDataset("ds-imported", name: request.name)
    }

    func startLoraTraining(_ request: LabLoraTrainingRequest) async throws -> LabLoraTrainingStartResponse {
        trainRequests.append(request)
        return LabLoraTrainingStartResponse(
            job: tlJob(jobId, .running),
            jobId: jobId,
            adapterId: "adapter-new"
        )
    }

    func listAdapters() async throws -> LabAdapterListResponse { adapterList }

    func activateAdapter(id: String, scale: Double) async throws -> LabAdapterActivateResponse {
        if let failActivate { throw failActivate }
        activations.append((id, scale))
        return LabAdapterActivateResponse(
            activeAdapterId: id,
            activeAdapterName: "name-\(id)",
            activeAdapterPath: "/adapters/\(id)",
            adapterScale: scale,
            hotSwapped: true
        )
    }

    func detachAdapter() async throws -> LabAdapterDetachResponse {
        detachCount += 1
        return LabAdapterDetachResponse()
    }

    func fuseAdapter(
        id: String,
        scale: Double?,
        outputName: String?,
        dequantize: Bool
    ) async throws -> LabAdapterFuseResponse {
        fuses.append((id, scale, outputName, dequantize))
        return LabAdapterFuseResponse(
            fusedModelId: "fused-\(id)",
            fusedModelPath: "/fused/\(id)",
            baseModel: "mlx-community/test-4bit",
            adapterId: id,
            scale: scale ?? 1.0
        )
    }

    func deleteAdapter(id: String) async throws -> LabAdapterDeleteResponse {
        if let failDelete { throw failDelete }
        deletes.append(id)
        return LabAdapterDeleteResponse(deleted: id)
    }
}

private final class TrainingLabFakeSecrets: ChatSecretStoring {
    var secret: String?
    func load() throws -> String? { secret }
    func store(_ secret: String) throws { self.secret = secret }
    func delete() throws { secret = nil }
}

private func tlWaitUntil(iterations: Int = 5_000, _ condition: @escaping () -> Bool) async -> Bool {
    for _ in 0..<iterations {
        if condition() { return true }
        await Task.yield()
    }
    return condition()
}

// MARK: - Client tests

final class PipTrainingLabClientTests: XCTestCase {
    private struct Captured {
        let method: String
        let path: String
        let query: String?
        let auth: String?
        let body: [String: Any]?
    }

    private var captured: [Captured] = []

    private func makeClient() -> PipLabsAPIClient {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [TrainingLabStubURLProtocol.self]
        return PipLabsAPIClient(
            baseURL: URL(string: "http://127.0.0.1:59999")!,
            token: "tok-abc",
            session: URLSession(configuration: config)
        )
    }

    private func stub(_ respond: @escaping (Captured) throws -> TrainingLabStubResponse) {
        captured = []
        TrainingLabStubURLProtocol.lock.lock()
        TrainingLabStubURLProtocol.handler = { [unowned self] request, body in
            let json = body.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            let item = Captured(
                method: request.httpMethod ?? "",
                path: request.url?.path ?? "",
                query: request.url?.query,
                auth: request.value(forHTTPHeaderField: "Authorization"),
                body: json
            )
            self.captured.append(item)
            return try respond(item)
        }
        TrainingLabStubURLProtocol.lock.unlock()
    }

    override func tearDown() {
        TrainingLabStubURLProtocol.lock.lock()
        TrainingLabStubURLProtocol.handler = nil
        TrainingLabStubURLProtocol.lock.unlock()
        super.tearDown()
    }

    private func assertLast(
        _ method: String,
        _ path: String,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        guard let last = captured.last else {
            return XCTFail("no request captured", file: file, line: line)
        }
        XCTAssertEqual(last.method, method, file: file, line: line)
        XCTAssertEqual(last.path, path, file: file, line: line)
        XCTAssertEqual(last.auth, "Bearer tok-abc", file: file, line: line)
    }

    func testListDatasetsDecodes() async throws {
        stub { _ in TrainingLabStubResponse(json: ["datasets": [tlEncode(tlDataset("ds-1"))]]) }
        let datasets = try await makeClient().listDatasets()
        assertLast("GET", "/v1/labs/datasets")
        XCTAssertEqual(datasets.map(\.datasetId), ["ds-1"])
        XCTAssertEqual(datasets.first?.trainCount, 8)
    }

    func testExportThreadsEncodesSnakeCaseBody() async throws {
        stub { _ in TrainingLabStubResponse(json: tlEncode(tlDataset("ds-x", name: "Mine"))) }
        let result = try await makeClient().exportThreadsToDataset(
            LabExportThreadsRequest(threadIds: ["t1", "t2"], name: "Mine", valRatio: 0.25, granularity: "turn")
        )
        assertLast("POST", "/v1/labs/datasets/from-threads")
        XCTAssertEqual(result.datasetId, "ds-x")
        XCTAssertEqual(captured.last?.body?["thread_ids"] as? [String], ["t1", "t2"])
        XCTAssertEqual(captured.last?.body?["val_ratio"] as? Double, 0.25)
        XCTAssertEqual(captured.last?.body?["include_system_prompt"] as? Bool, true)
        XCTAssertEqual(captured.last?.body?["granularity"] as? String, "turn")
    }

    func testImportDatasetEncodesSnakeCaseBody() async throws {
        stub { _ in TrainingLabStubResponse(json: tlEncode(tlDataset("ds-i"))) }
        let result = try await makeClient().importDataset(
            LabImportDatasetRequest(path: "/tmp/x.jsonl", scrubSecrets: true, rejectSecrets: false)
        )
        assertLast("POST", "/v1/labs/datasets/import")
        XCTAssertEqual(result.datasetId, "ds-i")
        XCTAssertEqual(captured.last?.body?["path"] as? String, "/tmp/x.jsonl")
        XCTAssertEqual(captured.last?.body?["scrub_secrets"] as? Bool, true)
        XCTAssertEqual(captured.last?.body?["reject_secrets"] as? Bool, false)
    }

    func testStartLoraTrainingEncodesHyperparametersAndDecodesJob() async throws {
        stub { _ in
            TrainingLabStubResponse(statusCode: 202, json: [
                "job": tlEncode(tlJob("job-9", .running)),
                "job_id": "job-9",
                "adapter_id": "adapter-9",
            ])
        }
        let response = try await makeClient().startLoraTraining(
            LabLoraTrainingRequest(
                baseModel: "base",
                datasetId: "ds-1",
                loraRank: 16,
                targetModules: ["q_proj", "v_proj"],
                iters: 40
            )
        )
        assertLast("POST", "/v1/labs/training/lora")
        XCTAssertEqual(response.jobId, "job-9")
        XCTAssertEqual(response.adapterId, "adapter-9")
        XCTAssertEqual(response.job.status, .running)
        let body = captured.last?.body
        XCTAssertEqual(body?["base_model"] as? String, "base")
        XCTAssertEqual(body?["dataset_id"] as? String, "ds-1")
        XCTAssertEqual(body?["lora_rank"] as? Int, 16)
        XCTAssertEqual(body?["iters"] as? Int, 40)
        XCTAssertEqual(body?["target_modules"] as? [String], ["q_proj", "v_proj"])
    }

    func testPauseResumeCancelRoutes() async throws {
        stub { request in
            let status: LabJobStatus = request.path.hasSuffix("/pause") ? .paused
                : request.path.hasSuffix("/resume") ? .running : .cancelled
            return TrainingLabStubResponse(json: [
                "job": tlEncode(tlJob("job-1", status)),
                "status": status.rawValue,
            ])
        }
        let client = makeClient()
        let paused = try await client.pauseJob(id: "job-1", reason: "user")
        assertLast("POST", "/v1/labs/jobs/job-1/pause")
        XCTAssertEqual(captured.last?.body?["reason"] as? String, "user")
        XCTAssertEqual(paused.status, .paused)

        let resumed = try await client.resumeJob(id: "job-1")
        assertLast("POST", "/v1/labs/jobs/job-1/resume")
        XCTAssertEqual(resumed.status, .running)

        let cancelled = try await client.cancelJob(id: "job-1", reason: "stop")
        assertLast("POST", "/v1/labs/jobs/job-1/cancel")
        XCTAssertEqual(captured.last?.body?["reason"] as? String, "stop")
        XCTAssertEqual(cancelled.status, .cancelled)
    }

    func testStreamJobEventsParsesSSEAndSendsAfterSeq() async throws {
        let sse = """
        id: 5
        event: step
        data: {"seq":5,"job_id":"job-1","event":"step","timestamp_ms":1,"data":{"step":2,"train_loss":1.5}}

        id: 6
        event: completed
        data: {"seq":6,"job_id":"job-1","event":"completed","timestamp_ms":2,"data":{"adapter_id":"a1"}}


        """
        stub { _ in TrainingLabStubResponse(sse: sse) }
        var events: [LabJobEvent] = []
        for try await event in makeClient().streamJobEvents(jobId: "job-1", afterSeq: 4) {
            events.append(event)
        }
        assertLast("GET", "/v1/labs/jobs/job-1/events")
        XCTAssertEqual(captured.last?.query, "after_seq=4")
        XCTAssertEqual(events.map(\.seq), [5, 6])
        XCTAssertEqual(events.map(\.event), ["step", "completed"])
        // Dict keys inside `data` must stay snake_case (the stores read "train_loss").
        XCTAssertNotNil(events.first?.data["train_loss"])
        XCTAssertNotNil(events.last?.data["adapter_id"])
    }

    func testListAdaptersDecodesSnakeCaseHyperparameters() async throws {
        stub { _ in
            TrainingLabStubResponse(json: [
                "adapters": [tlEncode(tlAdapter("a1", active: true, scale: 0.8))],
                "active_adapter_id": "a1",
                "active_adapter_name": "A One",
                "active_adapter_path": "/adapters/a1",
                "adapter_scale": 0.8,
            ])
        }
        let list = try await makeClient().listAdapters()
        assertLast("GET", "/v1/labs/adapters")
        XCTAssertEqual(list.activeAdapterId, "a1")
        XCTAssertEqual(list.adapterScale, 0.8, accuracy: 1e-9)
        XCTAssertEqual(list.adapters.first?.isActive, true)
        XCTAssertEqual(list.adapters.first?.rankValue, 8)
        XCTAssertNotNil(list.adapters.first?.hyperparameters["lora_rank"])
    }

    func testActivateEncodesScaleAndDecodes() async throws {
        stub { _ in
            TrainingLabStubResponse(json: [
                "active_adapter_id": "a1",
                "active_adapter_name": "A One",
                "active_adapter_path": "/adapters/a1",
                "adapter_scale": 1.25,
                "hot_swapped": true,
                "base_reloaded": false,
            ])
        }
        let res = try await makeClient().activateAdapter(id: "a1", scale: 1.25)
        assertLast("POST", "/v1/labs/adapters/a1/activate")
        XCTAssertEqual(captured.last?.body?["scale"] as? Double, 1.25)
        XCTAssertEqual(res.activeAdapterId, "a1")
        XCTAssertTrue(res.hotSwapped)
        XCTAssertFalse(res.baseReloaded)
    }

    func testDetachFuseDeleteRoutes() async throws {
        stub { request in
            switch request.path {
            case "/v1/labs/adapters/detach":
                return TrainingLabStubResponse(json: ["detached": true, "adapter_scale": 1.0])
            case "/v1/labs/adapters/a1/fuse":
                return TrainingLabStubResponse(json: [
                    "status": "fused",
                    "fused_model_id": "fused-a1",
                    "fused_model_path": "/fused/a1",
                    "base_model": "base",
                    "adapter_id": "a1",
                    "scale": 0.5,
                    "dequantize": true,
                ])
            default:
                return TrainingLabStubResponse(json: ["deleted": "a1", "adapter_id": "a1"])
            }
        }
        let client = makeClient()
        let detached = try await client.detachAdapter()
        assertLast("POST", "/v1/labs/adapters/detach")
        XCTAssertTrue(detached.detached)
        XCTAssertNil(detached.activeAdapterId)

        let fused = try await client.fuseAdapter(id: "a1", scale: 0.5, outputName: "my-fuse", dequantize: true)
        assertLast("POST", "/v1/labs/adapters/a1/fuse")
        XCTAssertEqual(captured.last?.body?["scale"] as? Double, 0.5)
        XCTAssertEqual(captured.last?.body?["output_name"] as? String, "my-fuse")
        XCTAssertEqual(captured.last?.body?["dequantize"] as? Bool, true)
        XCTAssertEqual(fused.fusedModelId, "fused-a1")

        let deleted = try await client.deleteAdapter(id: "a1")
        assertLast("DELETE", "/v1/labs/adapters/a1")
        XCTAssertEqual(deleted.deleted, "a1")
    }

    func testUnauthorizedSurfacesTypedError() async {
        stub { _ in
            TrainingLabStubResponse(statusCode: 401, json: ["error": ["code": "unauthorized", "message": "bad token"]])
        }
        do {
            _ = try await makeClient().listAdapters()
            XCTFail("expected 401 to throw")
        } catch let error as PipChatAPIError {
            XCTAssertEqual(error, .http(status: 401, code: "unauthorized", message: "bad token"))
        } catch {
            XCTFail("expected PipChatAPIError, got \(error)")
        }
    }

    func testDeleteConflictIsAnErrorNotSuccess() async {
        stub { _ in
            TrainingLabStubResponse(statusCode: 409, json: ["error": ["code": "adapter_active", "message": "adapter is active"]])
        }
        do {
            _ = try await makeClient().deleteAdapter(id: "a1")
            XCTFail("expected 409 to throw")
        } catch let error as PipChatAPIError {
            XCTAssertEqual(error, .http(status: 409, code: "adapter_active", message: "adapter is active"))
        } catch {
            XCTFail("expected PipChatAPIError, got \(error)")
        }
    }
}

// MARK: - PipTrainingStore tests

@MainActor
final class PipTrainingStoreLiveTests: XCTestCase {
    private func makeStore(_ transport: MockTrainingLabsTransport) async -> PipTrainingStore {
        let store = PipTrainingStore(transport: transport)
        await store.refresh()
        return store
    }

    func testRefreshLoadsDatasetsAndDefaultsModel() async {
        let mock = MockTrainingLabsTransport()
        let store = await makeStore(mock)
        XCTAssertEqual(store.datasets.map(\.datasetId), ["ds-1"])
        XCTAssertEqual(store.selectedDatasetId, "ds-1")
        XCTAssertEqual(store.selectedBaseModel, "mlx-community/test-4bit")
        XCTAssertTrue(store.canStartTraining)
    }

    func testStartStreamsStepsAndCompletes() async {
        let mock = MockTrainingLabsTransport()
        mock.scriptedStreams = [[
            tlStep(1, step: 1, loss: 2.0),
            tlStep(2, step: 2, loss: 1.5),
            tlEvent(3, "checkpoint", ["checkpoint_path": .string("/ckpt/step2")]),
            tlStep(4, step: 3, loss: 1.0),
            tlEvent(5, "completed", ["adapter_id": .string("adapter-final")]),
        ]]
        let store = await makeStore(mock)
        store.loraRank = 16
        store.totalSteps = 4
        var completed = 0
        await store.startTraining(onCompleted: { completed += 1 })

        let done = await tlWaitUntil { store.jobStatus == .completed }
        XCTAssertTrue(done)
        XCTAssertEqual(mock.trainRequests.count, 1)
        XCTAssertEqual(mock.trainRequests.first?.loraRank, 16)
        XCTAssertEqual(mock.trainRequests.first?.iters, 4)
        XCTAssertEqual(mock.streamCalls.first?.jobId, "job-1")
        XCTAssertEqual(mock.streamCalls.first?.afterSeq, 0)

        XCTAssertEqual(store.stepHistory.map(\.step), [1, 2, 3])
        XCTAssertEqual(store.currentStep, 3)
        XCTAssertEqual(store.latestTrainLoss ?? -1, 1.0, accuracy: 1e-9)
        XCTAssertEqual(store.latestValLoss ?? -1, 1.5, accuracy: 1e-9)
        XCTAssertEqual(store.latestGradNorm ?? -1, 1.25, accuracy: 1e-9)
        XCTAssertEqual(store.latestTokensPerSec ?? -1, 321.0, accuracy: 1e-9)
        XCTAssertEqual(store.peakMemoryGb, 3.0, accuracy: 1e-9)
        XCTAssertEqual(store.activeMemoryGb, 2.0, accuracy: 1e-9)
        XCTAssertEqual(store.lastCheckpointPath, "/ckpt/step2")
        XCTAssertEqual(store.lastCompletedAdapterId, "adapter-final")
        XCTAssertEqual(completed, 1)
        XCTAssertEqual(store.etaSeconds, 0.0, accuracy: 1e-9)
        XCTAssertEqual(store.progressFraction, 0.75, accuracy: 1e-9)
    }

    func testStepPointParsing() {
        XCTAssertNil(TrainingStepPoint.from(event: tlEvent(1, "checkpoint")))
        let point = TrainingStepPoint.from(event: tlStep(1, step: 2, loss: 0.5))
        XCTAssertEqual(point?.step, 2)
        XCTAssertEqual(point?.totalSteps, 4)
        XCTAssertEqual(point?.trainLoss ?? -1, 0.5, accuracy: 1e-9)
        XCTAssertEqual(point?.valLoss ?? -1, 1.0, accuracy: 1e-9)
        XCTAssertEqual(point?.progress ?? -1, 0.5, accuracy: 1e-9)
    }

    func testPauseThenResumeRestreamsAfterLastSeq() async {
        let mock = MockTrainingLabsTransport()
        mock.scriptedStreams = [
            [tlStep(1, step: 1, loss: 2.0), tlStep(2, step: 2, loss: 1.8)],
            [tlStep(3, step: 3, loss: 1.2), tlEvent(4, "completed", ["adapter_id": .string("adapter-new")])],
        ]
        let store = await makeStore(mock)
        await store.startTraining()
        // First stream finishes without a terminal event → wait for both steps.
        let reachedStep2 = await tlWaitUntil { store.currentStep == 2 }
        XCTAssertTrue(reachedStep2)

        await store.pauseTraining()
        XCTAssertEqual(mock.pauses.map(\.id), ["job-1"])
        XCTAssertEqual(store.jobStatus, .paused)
        XCTAssertTrue(store.isPaused)

        // A paused event from the stream keeps the paused status.
        store.applyJobEvent(tlEvent(3, "paused", ["checkpoint_path": .string("/ckpt/p")]))
        XCTAssertEqual(store.jobStatus, .paused)
        XCTAssertEqual(store.lastCheckpointPath, "/ckpt/p")

        await store.resumeTraining()
        XCTAssertEqual(mock.resumes, ["job-1"])
        let restreamed = await tlWaitUntil { mock.streamCalls.count == 2 }
        XCTAssertTrue(restreamed)
        XCTAssertEqual(mock.streamCalls.last?.jobId, "job-1")
        XCTAssertEqual(mock.streamCalls.last?.afterSeq, 3)
        let resumedDone = await tlWaitUntil { store.jobStatus == .completed }
        XCTAssertTrue(resumedDone)
        XCTAssertEqual(store.lastCompletedAdapterId, "adapter-new")
        XCTAssertEqual(store.currentStep, 3)
    }

    func testCancelCallsTransportAndSetsStatus() async {
        let mock = MockTrainingLabsTransport()
        let store = await makeStore(mock)
        await store.startTraining()
        XCTAssertEqual(store.jobStatus, .running)
        await store.cancelTraining()
        XCTAssertEqual(mock.cancels, ["job-1"])
        XCTAssertEqual(store.jobStatus, .cancelled)
        XCTAssertFalse(store.isRunning)
    }

    func testCancelledAndFailedEvents() {
        let store = PipTrainingStore(transport: nil)
        store.applyJobEvent(tlEvent(1, "cancelled"))
        XCTAssertEqual(store.jobStatus, .cancelled)
        store.applyJobEvent(tlEvent(2, "failed", ["error": .string("out of memory")]))
        XCTAssertEqual(store.jobStatus, .failed)
        XCTAssertEqual(store.errorMessage, "out of memory")
        store.applyJobEvent(tlEvent(3, "failed"))
        XCTAssertEqual(store.errorMessage, "LoRA training job failed.")
    }

    func testPauseFailureSetsErrorWithoutChangingStatus() async {
        let mock = MockTrainingLabsTransport()
        let store = await makeStore(mock)
        await store.startTraining()
        mock.failPause = PipChatAPIError.http(status: 409, code: "conflict", message: "not running")
        await store.pauseTraining()
        XCTAssertEqual(store.jobStatus, .running)
        XCTAssertNotNil(store.errorMessage)
    }

    func testExportAndImportInsertAndSelectDataset() async {
        let mock = MockTrainingLabsTransport()
        let store = await makeStore(mock)

        store.selectedThreadIds = ["t2", "t1"]
        store.exportDatasetName = "  Exported  "
        await store.exportSelectedThreads()
        XCTAssertEqual(mock.exportRequests.first?.threadIds, ["t1", "t2"])
        XCTAssertEqual(mock.exportRequests.first?.name, "Exported")
        XCTAssertEqual(store.datasets.first?.datasetId, "ds-exported")
        XCTAssertEqual(store.selectedDatasetId, "ds-exported")
        XCTAssertNil(store.errorMessage)

        store.importDatasetName = "Imported"
        await store.importLocalJSONL(path: " /tmp/data.jsonl ")
        XCTAssertEqual(mock.importRequests.first?.path, "/tmp/data.jsonl")
        XCTAssertEqual(mock.importRequests.first?.name, "Imported")
        XCTAssertEqual(store.datasets.first?.datasetId, "ds-imported")
        XCTAssertEqual(store.selectedDatasetId, "ds-imported")
        XCTAssertEqual(store.datasets.count, 3)
    }

    func testExportWithoutSelectionSetsError() async {
        let store = await makeStore(MockTrainingLabsTransport())
        await store.exportSelectedThreads()
        XCTAssertNotNil(store.errorMessage)
        XCTAssertEqual(store.datasets.count, 1)
    }

    func testOfflineActionsSetErrorAndDoNotCrash() async {
        let store = PipTrainingStore(transport: nil)
        store.selectedBaseModel = "m"
        store.selectedThreadIds = ["t1"]
        XCTAssertFalse(store.canStartTraining)

        await store.exportSelectedThreads()
        XCTAssertNotNil(store.errorMessage)
        store.dismissMessages()

        await store.importLocalJSONL(path: "/tmp/x.jsonl")
        XCTAssertNotNil(store.errorMessage)
        store.dismissMessages()

        await store.startTraining()
        XCTAssertNotNil(store.errorMessage)
        XCTAssertNil(store.jobStatus)

        await store.pauseTraining()
        await store.resumeTraining()
        await store.cancelTraining()
        await store.refresh()
        XCTAssertFalse(store.isConnected)
    }
}

// MARK: - PipAdapterStore tests

@MainActor
final class PipAdapterStoreLiveTests: XCTestCase {
    private func makeMock(activeId: String? = nil, scale: Double = 1.0) -> MockTrainingLabsTransport {
        let mock = MockTrainingLabsTransport()
        mock.adapterList = LabAdapterListResponse(
            adapters: [
                tlAdapter("a1", name: "One", active: activeId == "a1", scale: activeId == "a1" ? scale : nil),
                tlAdapter("a2", name: "Two"),
            ],
            activeAdapterId: activeId,
            activeAdapterName: activeId.map { _ in "One" },
            activeAdapterPath: activeId.map { "/adapters/\($0)" },
            adapterScale: scale
        )
        return mock
    }

    func testRefreshPopulatesAdaptersAndActiveState() async {
        let store = PipAdapterStore(transport: makeMock(activeId: "a1", scale: 0.8))
        await store.refresh()
        XCTAssertEqual(store.adapters.map(\.adapterId), ["a1", "a2"])
        XCTAssertEqual(store.activeAdapterId, "a1")
        XCTAssertEqual(store.activeAdapterName, "One")
        XCTAssertEqual(store.adapterScale, 0.8, accuracy: 1e-9)
        XCTAssertTrue(store.hasActiveAdapter)
        XCTAssertEqual(store.provenanceLabel, LabProvenanceKind.liveMLX.label)
    }

    func testActivateUpdatesRowsAndFiresCallback() async {
        let mock = makeMock()
        let store = PipAdapterStore(transport: mock)
        var changes = 0
        store.setOnAdapterChanged { changes += 1 }
        await store.refresh()

        await store.activate(adapterId: "a2", scale: 1.5)
        XCTAssertEqual(mock.activations.last?.id, "a2")
        XCTAssertEqual(mock.activations.last?.scale ?? -1, 1.5, accuracy: 1e-9)
        XCTAssertEqual(store.activeAdapterId, "a2")
        XCTAssertEqual(store.adapterScale, 1.5, accuracy: 1e-9)
        XCTAssertEqual(store.adapters.first { $0.adapterId == "a2" }?.isActive, true)
        XCTAssertEqual(store.adapters.first { $0.adapterId == "a2" }?.activeScale ?? -1, 1.5, accuracy: 1e-9)
        XCTAssertEqual(store.adapters.first { $0.adapterId == "a1" }?.isActive, false)
        XCTAssertNil(store.adapters.first { $0.adapterId == "a1" }?.activeScale)
        XCTAssertEqual(changes, 1)
    }

    func testActivateClampsScale() async {
        let mock = makeMock()
        let store = PipAdapterStore(transport: mock)
        await store.refresh()
        await store.activate(adapterId: "a1", scale: 2.5)
        XCTAssertEqual(mock.activations.last?.scale ?? -1, 2.0, accuracy: 1e-9)
        await store.activate(adapterId: "a1", scale: -1)
        XCTAssertEqual(mock.activations.last?.scale ?? -1, 0.0, accuracy: 1e-9)
        XCTAssertTrue(store.isBypassedToBase)
    }

    func testFailedActivateDoesNotFireCallbackOrChangeState() async {
        let mock = makeMock()
        mock.failActivate = PipChatAPIError.http(status: 500, code: "boom", message: "fail")
        let store = PipAdapterStore(transport: mock)
        var changes = 0
        store.setOnAdapterChanged { changes += 1 }
        await store.refresh()
        await store.activate(adapterId: "a1")
        XCTAssertEqual(changes, 0)
        XCTAssertNil(store.activeAdapterId)
        XCTAssertNotNil(store.errorMessage)
    }

    func testApplyScaleReactivatesActiveAdapter() async {
        let mock = makeMock(activeId: "a1", scale: 1.0)
        let store = PipAdapterStore(transport: mock)
        await store.refresh()
        await store.applyScale(0.4)
        XCTAssertEqual(mock.activations.count, 1)
        XCTAssertEqual(mock.activations.first?.id, "a1")
        XCTAssertEqual(mock.activations.first?.scale ?? -1, 0.4, accuracy: 1e-9)

        // No active adapter → only the local scale changes, no transport call.
        let idle = PipAdapterStore(transport: makeMock())
        await idle.refresh()
        await idle.applyScale(1.7)
        XCTAssertEqual(idle.adapterScale, 1.7, accuracy: 1e-9)
    }

    func testDetachClearsActiveState() async {
        let mock = makeMock(activeId: "a1", scale: 0.8)
        let store = PipAdapterStore(transport: mock)
        var changes = 0
        store.setOnAdapterChanged { changes += 1 }
        await store.refresh()
        await store.detach()
        XCTAssertEqual(mock.detachCount, 1)
        XCTAssertNil(store.activeAdapterId)
        XCTAssertNil(store.activeAdapterName)
        XCTAssertFalse(store.hasActiveAdapter)
        XCTAssertTrue(store.adapters.allSatisfy { !$0.isActive })
        XCTAssertEqual(changes, 1)
    }

    func testFuseStoresResultAndUsesActiveScale() async {
        let mock = makeMock(activeId: "a1", scale: 0.6)
        let store = PipAdapterStore(transport: mock)
        await store.refresh()

        await store.fuse(adapterId: "a1", outputName: "fused-out", dequantize: true)
        XCTAssertEqual(mock.fuses.last?.scale ?? -1, 0.6, accuracy: 1e-9)
        XCTAssertEqual(mock.fuses.last?.name, "fused-out")
        XCTAssertEqual(mock.fuses.last?.dequantize, true)
        XCTAssertEqual(store.lastFuseResult?.fusedModelId, "fused-a1")

        await store.fuse(adapterId: "a2")
        XCTAssertEqual(mock.fuses.last?.scale ?? -1, 1.0, accuracy: 1e-9)
        XCTAssertEqual(store.lastFuseResult?.adapterId, "a2")
    }

    func testDeleteActiveAdapterRefusedLocally() async {
        let mock = makeMock(activeId: "a1", scale: 1.0)
        let store = PipAdapterStore(transport: mock)
        var changes = 0
        store.setOnAdapterChanged { changes += 1 }
        await store.refresh()
        await store.delete(adapterId: "a1")
        XCTAssertTrue(mock.deletes.isEmpty)
        XCTAssertNotNil(store.errorMessage)
        XCTAssertEqual(store.adapters.count, 2)
        XCTAssertEqual(changes, 0)
    }

    func testDeleteInactiveAdapterCallsTransportAndRemovesRow() async {
        let mock = makeMock(activeId: "a1", scale: 1.0)
        let store = PipAdapterStore(transport: mock)
        var changes = 0
        store.setOnAdapterChanged { changes += 1 }
        await store.refresh()
        await store.delete(adapterId: "a2")
        XCTAssertEqual(mock.deletes, ["a2"])
        XCTAssertEqual(store.adapters.map(\.adapterId), ["a1"])
        XCTAssertEqual(changes, 1)
    }

    func testDeleteServerFailureKeepsRowAndSkipsCallback() async {
        let mock = makeMock()
        mock.failDelete = PipChatAPIError.http(status: 409, code: "adapter_active", message: "active")
        let store = PipAdapterStore(transport: mock)
        var changes = 0
        store.setOnAdapterChanged { changes += 1 }
        await store.refresh()
        await store.delete(adapterId: "a2")
        XCTAssertEqual(store.adapters.count, 2)
        XCTAssertNotNil(store.errorMessage)
        XCTAssertEqual(changes, 0)
    }

    func testOfflineActionsSetErrors() async {
        let store = PipAdapterStore(transport: nil)
        await store.activate(adapterId: "a1")
        XCTAssertNotNil(store.errorMessage)
        await store.detach()
        await store.fuse(adapterId: "a1")
        await store.delete(adapterId: "a1")
        XCTAssertNil(store.lastFuseResult)
        XCTAssertEqual(store.provenanceLabel, LabProvenanceKind.sampleFixture.label)
    }
}

// MARK: - Chat pill / toggle tests

@MainActor
final class PipChatAdapterPillLiveTests: XCTestCase {
    private func makeStore(
        activeId: String? = "a1",
        scale: Double = 0.8
    ) async -> (PipChatStore, MockTrainingLabsTransport) {
        let mock = MockTrainingLabsTransport()
        mock.caps = LabCapabilities(
            activeProvider: ChatProviderPreset.mlxLocal.rawValue,
            providerKind: "mlx",
            mlxInstalled: true,
            whiteboxSupported: true,
            loraSupported: true,
            provenance: .liveMLX,
            activeAdapterId: activeId,
            activeAdapterName: activeId.map { _ in "My LoRA" },
            activeAdapterPath: activeId.map { "/adapters/\($0)" },
            adapterScale: scale
        )
        mock.adapterList = LabAdapterListResponse(
            adapters: [tlAdapter("a1", name: "My LoRA"), tlAdapter("a2", name: "Other")],
            activeAdapterId: activeId,
            activeAdapterName: activeId.map { _ in "My LoRA" },
            activeAdapterPath: activeId.map { "/adapters/\($0)" },
            adapterScale: scale
        )
        let store = PipChatStore(
            transport: nil,
            labsTransport: mock,
            secrets: TrainingLabFakeSecrets()
        )
        await store.refreshLabsTelemetry()
        return (store, mock)
    }

    func testTelemetryActivatesPillAndMirrorsIntoAdapterStore() async {
        let (store, _) = await makeStore()
        XCTAssertTrue(store.isLocalMLXActive)
        XCTAssertTrue(store.hasActiveAdapter)
        XCTAssertFalse(store.isAdapterBypassedToBase)
        XCTAssertEqual(store.activeAdapterId, "a1")
        XCTAssertEqual(store.activeAdapterScale, 0.8, accuracy: 1e-9)
        XCTAssertEqual(store.activeAdapterPillLabel, "LoRA · My LoRA · 0.80×")
        XCTAssertEqual(store.adapterStore.activeAdapterId, "a1")
        XCTAssertEqual(store.adapterStore.adapterScale, 0.8, accuracy: 1e-9)
    }

    func testToggleBaseModeBypassesThenRestoresScale() async {
        let (store, mock) = await makeStore()

        await store.toggleAdapterBaseMode()
        XCTAssertEqual(mock.activations.last?.id, "a1")
        XCTAssertEqual(mock.activations.last?.scale ?? -1, 0.0, accuracy: 1e-9)
        XCTAssertTrue(store.isAdapterBypassedToBase)
        XCTAssertTrue(store.activeAdapterPillLabel.hasPrefix("Base"))
        XCTAssertTrue(store.adapterStore.isBypassedToBase)

        await store.toggleAdapterBaseMode()
        XCTAssertEqual(mock.activations.count, 2)
        XCTAssertEqual(mock.activations.last?.scale ?? -1, 0.8, accuracy: 1e-9)
        XCTAssertFalse(store.isAdapterBypassedToBase)
        XCTAssertEqual(store.activeAdapterScale, 0.8, accuracy: 1e-9)
        XCTAssertEqual(store.activeAdapterPillLabel, "LoRA · name-a1 · 0.80×")
    }

    func testToggleWithoutAdapterIsNoOp() async {
        let (store, mock) = await makeStore(activeId: nil, scale: 1.0)
        XCTAssertFalse(store.hasActiveAdapter)
        await store.toggleAdapterBaseMode()
        XCTAssertTrue(mock.activations.isEmpty)
    }

    func testDetachClearsPillAndMirror() async {
        let (store, mock) = await makeStore()
        await store.detachAdapter()
        XCTAssertEqual(mock.detachCount, 1)
        XCTAssertFalse(store.hasActiveAdapter)
        XCTAssertNil(store.activeAdapterId)
        XCTAssertEqual(store.activeAdapterScale, 1.0, accuracy: 1e-9)
        XCTAssertNil(store.adapterStore.activeAdapterId)
        XCTAssertFalse(store.adapterStore.hasActiveAdapter)
    }

    func testChatActivateMirrorsIntoAdapterStore() async {
        let (store, mock) = await makeStore(activeId: nil, scale: 1.0)
        await store.adapterStore.refresh()
        await store.activateAdapter(id: "a2", scale: 1.4)
        XCTAssertEqual(mock.activations.last?.id, "a2")
        XCTAssertEqual(store.activeAdapterId, "a2")
        XCTAssertEqual(store.adapterStore.activeAdapterId, "a2")
        XCTAssertEqual(store.adapterStore.adapterScale, 1.4, accuracy: 1e-9)
        XCTAssertEqual(store.adapterStore.adapters.first { $0.adapterId == "a2" }?.isActive, true)

        await store.setAdapterScale(0.5)
        XCTAssertEqual(mock.activations.last?.id, "a2")
        XCTAssertEqual(mock.activations.last?.scale ?? -1, 0.5, accuracy: 1e-9)
        XCTAssertEqual(store.adapterStore.adapterScale, 0.5, accuracy: 1e-9)
    }

    func testAdapterStoreActivateFlowsBackIntoChatStore() async {
        let (store, mock) = await makeStore(activeId: nil, scale: 1.0)
        await store.adapterStore.refresh()
        await store.adapterStore.activate(adapterId: "a2", scale: 1.5)
        XCTAssertEqual(mock.activations.last?.id, "a2")
        XCTAssertEqual(store.activeAdapterId, "a2")
        XCTAssertEqual(store.activeAdapterScale, 1.5, accuracy: 1e-9)
        XCTAssertTrue(store.hasActiveAdapter)

        await store.adapterStore.detach()
        XCTAssertNil(store.activeAdapterId)
        XCTAssertFalse(store.hasActiveAdapter)
    }
}
